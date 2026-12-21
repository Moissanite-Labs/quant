import Init

namespace RouterFlip
open Int (ofNat negSucc subNatNat)

-- Normalize a signed difference before transporting arithmetic to Int.
theorem drop (a b : Nat) : a+b-b = a := by
  induction b with
  | zero => rfl
  | succ b ih => exact (Nat.succ_sub_succ _ _).trans ih

theorem under (a b : Nat) : b-(a+b) = 0 := by
  induction b with
  | zero => exact Nat.zero_sub _
  | succ b ih => exact (Nat.succ_sub_succ _ _).trans ih

theorem pos (a b : Nat) : subNatNat (a+b) b = ofNat a := by
  unfold subNatNat
  rw [under, drop]

theorem neg (a b : Nat) : subNatNat b (a.succ+b) = negSucc a := by
  unfold subNatNat
  rw [drop]

theorem split (a b : Nat) :
    (∃ k : Nat, a = k+b) ∨ (∃ k : Nat, b = k.succ+a) := by
  cases Nat.lt_or_ge a b with
  | inr h =>
    obtain ⟨k,hk⟩ := Nat.le.dest h
    exact .inl ⟨k, hk.symm.trans (Nat.add_comm ..)⟩
  | inl h =>
    obtain ⟨k,hk⟩ := Nat.le.dest h
    exact .inr ⟨k, hk.symm.trans ((Nat.add_comm ..).trans (Nat.succ_add k a).symm)⟩

theorem shift (a b c : Nat) : subNatNat (a+c) (b+c) = subNatNat a b := by
  rcases split a b with ⟨k,rfl⟩ | ⟨k,rfl⟩
  · rw [Nat.add_assoc, pos, pos]
  · rw [Nat.add_assoc, neg, neg]

theorem plusNat (a b c : Nat) :
    subNatNat a b + ofNat c = subNatNat (a+c) b := by
  rcases split a b with ⟨k,rfl⟩ | ⟨k,rfl⟩
  · rw [pos, Nat.add_assoc, Nat.add_comm b c, ← Nat.add_assoc, pos]
    rfl
  · rw [neg, Nat.add_comm a c, shift]
    rfl

theorem minusNat (a b c : Nat) :
    subNatNat a b + negSucc c = subNatNat a (b+c.succ) := by
  rcases split a b with ⟨k,rfl⟩ | ⟨k,rfl⟩
  · rw [pos, Nat.add_comm b, shift]
    rfl
  · rw [neg, Nat.add_assoc, Nat.add_comm a, ← Nat.add_assoc, Nat.succ_add, neg]
    rfl

def p : Int → Nat | .ofNat n => n | .negSucc _ => 0
def n : Int → Nat | .ofNat _ => 0 | .negSucc m => m.succ

theorem reprInt (x : Int) : subNatNat (p x) (n x) = x := by
  cases x with
  | ofNat a => exact pos a 0
  | negSucc a => exact neg a 0

theorem append (a b : Nat) (x : Int) :
    subNatNat a b + x = subNatNat (a+p x) (b+n x) := by
  cases x
  · exact plusNat ..
  · exact minusNat ..

theorem combine (a b c d : Nat) :
    subNatNat a b + subNatNat c d = subNatNat (a+c) (b+d) := by
  rcases split c d with ⟨k,rfl⟩ | ⟨k,rfl⟩
  · rw [pos, plusNat, ← Nat.add_assoc, shift]
  · rw [neg, minusNat, ← Nat.add_assoc, shift]

theorem assoc (x y z : Int) : x+y+z = x+(y+z) := by
  conv => lhs; lhs; lhs; rw [← reprInt x]
  conv => rhs; lhs; rw [← reprInt x]
  conv => rhs; rhs; lhs; rw [← reprInt y]
  rw [append, append, append (p y), combine, Nat.add_assoc, Nat.add_assoc]

theorem comm (x y : Int) : x+y = y+x := by
  rw [← reprInt x, ← reprInt y, combine, combine, Nat.add_comm (p x), Nat.add_comm (n x)]

theorem zero (x : Int) : x+0 = x := by cases x <;> rfl

theorem invAux (a : Nat) : subNatNat a.succ a.succ = 0 := by
  conv => lhs; arg 1; rw [← Nat.zero_add a.succ]
  exact pos 0 _

theorem inv (x : Int) : x + -x = 0 := by
  cases x with
  | ofNat a => cases a with
    | zero => rfl
    | succ a => rw [show ofNat a.succ + -ofNat a.succ = subNatNat a.succ a.succ from rfl]
                exact invAux a
  | negSucc a => exact invAux a

theorem sub (x y : Int) : x-y = x + -y := rfl
theorem leftZero (x : Int) : 0+x = x := (comm ..).trans (zero _)
theorem cancel (x y : Int) : x+y-y = x := by rw [sub, assoc, inv, zero]
theorem restore (x y : Int) : x-y+y = x := by rw [sub, assoc, comm (-y), inv, zero]
theorem doubleNeg (x : Int) : - -x = x := by
  rw [← leftZero (- -x), ← inv x, assoc, inv, zero]

theorem swap (a b c d : Int) : a+b+(c+d) = a+c+(b+d) := by
  rw [assoc, ← assoc b, comm b c, assoc c, assoc]

theorem negAdd (x y : Int) : -(x+y) = -x + -y := by
  rw [← leftZero (-(x+y)), ← inv x]
  conv => lhs; lhs; rw [← zero (x + -x), ← inv y, swap]
  rw [comm (x+y), assoc, inv, zero]

theorem negSub (x y : Int) : -(x-y) = y-x := by
  rw [sub, negAdd, doubleNeg, comm, sub]

theorem diffAdd (a b c d : Int) : (a+b)-(c+d) = (a-c)+(b-d) := by
  rw [sub, negAdd, swap]; rfl

theorem telescope (a b c : Int) : (a-b)+(b-c) = a-c := by
  rw [sub b, ← assoc, restore, sub]

theorem diffShift (a b c : Int) : (a-c)-(b-c) = a-b := by
  rw [sub (a-c), negSub, telescope]

theorem mulDecode (x a b : Nat) :
    ofNat x * subNatNat a b = subNatNat (x*a) (x*b) := by
  rcases split a b with ⟨k,rfl⟩ | ⟨k,rfl⟩
  · rw [pos, Nat.mul_add, pos]; rfl
  · rw [neg, Nat.mul_add]
    change Int.negOfNat (x*k.succ) = _
    cases x*k.succ with
    | zero => rw [Nat.zero_add]; exact (show subNatNat (x*a) (x*a) = 0 by
        conv => lhs; arg 1; rw [← Nat.zero_add (x*a)]
        exact pos 0 _).symm
    | succ m => exact (neg m _).symm

theorem scaleAdd (x : Nat) (y z : Int) : ofNat x * (y+z) = ofNat x*y + ofNat x*z := by
  rw [← reprInt y, ← reprInt z, combine, mulDecode, mulDecode, mulDecode, combine,
      Nat.mul_add, Nat.mul_add]

theorem negativeScale (x : Nat) (y : Int) : negSucc x*y = -(ofNat x.succ*y) := by
  cases y with
  | ofNat m => rfl
  | negSucc m => exact (doubleNeg (ofNat (x.succ*m.succ))).symm

theorem dist (x y z : Int) : x*(y+z) = x*y+x*z := by
  cases x with
  | ofNat m => exact scaleAdd ..
  | negSucc m => rw [negativeScale, scaleAdd, negAdd, negativeScale, negativeScale]

theorem mulComm (x y : Int) : x*y = y*x := by
  cases x <;> cases y
  · exact congrArg ofNat (Nat.mul_comm ..)
  · exact congrArg Int.negOfNat (Nat.mul_comm ..)
  · exact congrArg Int.negOfNat (Nat.mul_comm ..)
  · exact congrArg ofNat (Nat.mul_comm ..)

theorem mulSub (x y z : Int) : x*(y-z) = x*y-x*z := by
  rw [← cancel (x*(y-z)) (x*z), ← dist, restore]

theorem subMul (x y z : Int) : (x-y)*z = x*z-y*z := by
  rw [mulComm, mulSub, mulComm z, mulComm z]

theorem reflLe (x : Int) : x ≤ x := by
  change (x + -x).NonNeg
  rw [inv]; exact .mk 0

theorem addLe {a b c d : Int} (h : a ≤ b) (k : c ≤ d) : a+c ≤ b+d := by
  change ((b+d)-(a+c)).NonNeg
  rw [diffAdd]
  change (b-a).NonNeg at h
  change (d-c).NonNeg at k
  generalize b-a = x at *
  generalize d-c = y at *
  cases h with | mk i => cases k with | mk j => exact .mk (i+j)

theorem trans {a b c : Int} (h : a ≤ b) (k : b ≤ c) : a ≤ c := by
  have t := addLe h k
  rw [comm b c] at t
  have u := addLe t (reflLe (-b))
  exact (show a ≤ c by
    change a+b-b ≤ c+b-b at u
    rw [cancel, cancel] at u
    exact u)

theorem move {a b c : Int} (h : a ≤ b+c) : a-c ≤ b := by
  have t : a-c ≤ b+c-c := addLe h (reflLe (-c))
  rw [cancel] at t
  exact t

theorem back {a b c : Int} (h : a-c ≤ b) : a ≤ b+c := by
  have t := addLe h (reflLe c)
  rw [restore] at t
  exact t

theorem total (x y : Int) : x ≤ y ∨ y ≤ x := by
  change (y-x).NonNeg ∨ (x-y).NonNeg
  rw [← negSub y]
  cases y-x with
  | ofNat i => exact .inl (.mk i)
  | negSucc i => exact .inr (.mk i.succ)

theorem strictAdd {a b c d : Int} (h : a < b) (k : c ≤ d) : a+c < b+d := by
  change a+c+1 ≤ b+d
  rw [assoc, comm c, ← assoc]
  exact addLe h k

theorem strictTrans {a b c : Int} (h : a < b) (k : b ≤ c) : a < c :=
  trans (a := a+1) h k

theorem strictMove {a b c : Int} (h : a < b+c) : a-c < b := by
  change a-c+1 ≤ b
  rw [sub, assoc, comm (-c), ← assoc]
  exact move (a := a+1) h

theorem strictBack {a b c : Int} (h : a-c < b) : a < b+c := by
  have t := strictAdd h (reflLe c)
  rw [restore] at t
  exact t

theorem irreflexive (a : Int) (h : a < a) : False := by
  change (a-(a+1)).NonNeg at h
  rw [sub, negAdd, ← assoc, inv, leftZero] at h
  cases h
