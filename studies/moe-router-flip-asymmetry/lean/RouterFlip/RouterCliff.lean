import RouterFlip.QuantGap

namespace RouterFlip
variable {d E : Nat}

theorem before {a b c : Int} (h : a ≤ b) (k : b < c) : a < c :=
  trans (addLe h (reflLe 1)) k

theorem halfBudget {x y m : Int} (hx : x+x < m) (hy : y+y < m) : x+y < m := by
  cases total x y with
  | inl h => exact before (addLe h (reflLe _)) hy
  | inr h => exact before (addLe (reflLe _) h) hx

theorem cliffIdentity (a b u v : Int) :
    (v-b)-(u-a) = (v-u)+(a-b) := by
  rw [sub (v-b), negSub, sub v, sub a, swap, sub, sub, comm (-b), swap v a]

theorem flipIff (a b u v : Int) :
    a-b < (v-b)-(u-a) ↔ u < v := by
  rw [cliffIdentity]
  constructor
  · intro h
    have t := strictMove h
    rw [sub (a-b), inv] at t
    have s := strictAdd t (reflLe u)
    rw [leftZero, restore] at s
    exact s
  · intro h
    have t := strictAdd h (reflLe (-u))
    rw [inv] at t
    have s := strictAdd t (reflLe (a-b))
    rw [leftZero] at s
    exact s

theorem exactFlip (z w : Vec E) (a b : Fin E) (lead : z b < z a)
    (cross : z a-z b < delta w z b - delta w z a) :
    z b < z a ∧ w a < w b := ⟨lead, (flipIff ..).mp cross⟩

def Within (m x : Int) := mag x + mag x < m

theorem preserve {a b u v m : Int} (margin : m ≤ a-b)
    (hu : Within m (u-a)) (hv : Within m (v-b)) : v < u := by
  have h := strictTrans (halfBudget hu hv) margin
  have t := before (addLe (lower (u-a)) (upper (v-b))) h
  rw [comm (-(u-a)), ← sub, cliffIdentity] at t
  have k := strictAdd t (reflLe (-(a-b)))
  rw [inv, ← sub, cancel] at k
  have s := strictAdd k (reflLe u)
  rw [restore, leftZero] at s
  exact s

-- S is the chosen k-set. Strict separation makes tie-breaking irrelevant.
def Separated (z : Vec E) (S : Fin E → Prop) :=
  ∀ a b, S a → ¬ S b → z b < z a

theorem topKStable (z w : Vec E) (S : Fin E → Prop) (m : Int)
    (gap : ∀ a b, S a → ¬ S b → m ≤ z a-z b)
    (small : ∀ i, Within m (delta w z i)) : Separated w S :=
  fun a b ha hb => preserve (gap a b ha hb) (small a) (small b)

theorem topKLost (z w : Vec E) (S : Fin E → Prop) (a b : Fin E)
    (ha : S a) (hb : ¬ S b) (cross : z a-z b < delta w z b - delta w z a) :
    ¬ Separated w S := by
  intro h
  have t : w a < w b := (flipIff ..).mp cross
  have u := strictAdd t (reflLe 1)
  have v := trans (a := w a+1+1) u (h a b ha hb)
  have k := addLe v (reflLe (-(w a)))
  change w a+1+1-w a ≤ w a-w a at k
  rw [assoc (w a), comm (w a), cancel, sub, inv] at k
  exact (show ¬ (1+1 : Int) ≤ 0 by decide) k

def dot (w x : Vec d) := sum (fun i => w i * x i) (List.finRange d)

theorem linearPerturbation (w x y : Vec d) :
    dot w y - dot w x = dot w (delta y x) := by
  unfold dot
  rw [← sumSub]
  generalize List.finRange d = is
  induction is with
  | nil => rfl
  | cons i is ih => rw [sum, sum, ih]; unfold delta; rw [mulSub]

theorem rowDifference (a b x : Vec d) :
    dot a x - dot b x = dot (delta a b) x := by
  unfold dot
  rw [← sumSub]
  generalize List.finRange d = is
  induction is with
  | nil => rfl
  | cons i is ih => rw [sum, sum, ih]; unfold delta; rw [subMul]

theorem symmetricScore (w x y : Vec d) (h : y = x) : dot w y - dot w x = 0 := by
  rw [h, sub, inv]

theorem symmetricDepth {α : Type} (step : Nat → α → α) (x y : Nat → α)
    (init : x 0 = y 0) (hx : ∀ i, x (i+1) = step i (x i))
    (hy : ∀ i, y (i+1) = step i (y i)) (route : Nat → α → Fin E) (i : Nat) :
    route i (x i) = route i (y i) := by
  have h : ∀ j, x j = y j := by
    intro j
    induction j with
    | zero => exact init
    | succ j ih => rw [hx, hy, ih]
  rw [h]

theorem errorDot (w : Vec d) (q r : Quant d) (x : Vec d) :
    dot w (delta (r x) (q x)) = dot w (delta (err r x) (err q x)) := by
  unfold dot
  generalize List.finRange d = is
  induction is with
  | nil => rfl
  | cons i is ih => rw [sum, sum, ih, asymmetricGap]; rfl

theorem asymmetricFlip (a b : Vec d) (q r : Quant d) (x : Vec d)
    (cross : dot (delta a b) (q x) < dot (delta b a) (delta (err r x) (err q x))) :
    dot a (r x) < dot b (r x) := by
  apply (flipIff (dot a (q x)) (dot b (q x)) ..).mp
  rw [linearPerturbation, linearPerturbation, rowDifference, rowDifference, errorDot]
  exact cross

-- Scores 0 and x, with constant experts 0 and 1. D is the denominator.
def gate (D : Nat) (x : Int) : Int := if 0 < x then Int.ofNat D else 0

theorem noLipschitz (K : Nat) :
    ∃ D : Nat, 0 < D ∧
      K * ((1 : Int) - (-1)).natAbs < (gate D 1 - gate D (-1)).natAbs := by
  refine ⟨(K*2).succ, Nat.zero_lt_succ _, ?_⟩
  change K*2 < (Int.ofNat (K*2).succ - 0).natAbs
  rw [sub, show -(0 : Int) = 0 from rfl, zero]
  exact Nat.lt_succ_self _

theorem expertSwitch {m : Nat} (A B : Vec d → Vec m) (h h' : Vec d)
    (floor drift : Int) (sep : floor ≤ l1 (delta (B h) (A h)))
    (slow : l1 (delta (B h') (B h)) ≤ drift) :
    floor - drift ≤ l1 (delta (B h') (A h)) := by
  apply move
  exact trans sep (trans (back (outputJump (A h) (B h) (B h')))
    (addLe (reflLe _) slow))
