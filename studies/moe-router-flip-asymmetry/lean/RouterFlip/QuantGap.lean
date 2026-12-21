import RouterFlip.Arithmetic

namespace RouterFlip

-- Coordinates are numerators in units of 1/D for any common D > 0.
-- Products have units 1/D². All comparisons are homogeneous.
abbrev Vec (d : Nat) := Fin d → Int
abbrev Quant (d : Nat) := Vec d → Vec d
variable {d : Nat}

def delta (u v : Vec d) : Vec d := fun i => u i - v i
def err (q : Quant d) (x : Vec d) := delta (q x) x

def mag (x : Int) := if x ≤ -x then -x else x

theorem upper (x : Int) : x ≤ mag x := by
  unfold mag
  split
  · assumption
  · exact reflLe _

theorem lower (x : Int) : -x ≤ mag x := by
  unfold mag
  split
  · exact reflLe _
  · rename_i h
    exact (total x (-x)).resolve_left h

theorem envelope {x r : Int} (h : x ≤ r) (k : -x ≤ r) : mag x ≤ r := by
  unfold mag
  split <;> assumption

theorem triangle (x y : Int) : mag (x+y) ≤ mag x + mag y := by
  apply envelope (addLe (upper _) (upper _))
  rw [negAdd]
  exact addLe (lower _) (lower _)

theorem reverseTriangle (x y : Int) : mag x - mag y ≤ mag (y-x) := by
  apply move
  apply envelope
  · have h := addLe (lower (y-x)) (upper y)
    rw [negSub, restore] at h
    exact h
  · have h := addLe (upper (y-x)) (lower y)
    change y + -x + -y ≤ _ at h
    rw [comm y, assoc, inv, zero] at h
    exact h

theorem symmetricGap (q : Quant d) (x : Vec d) (i : Fin d) :
    delta (q x) (q x) i = 0 := inv _

theorem symmetricMagnitude (q : Quant d) (x : Vec d) (i : Fin d) :
    mag (delta (q x) (q x) i) = 0 := by rw [symmetricGap]; rfl

theorem asymmetricGap (a b : Quant d) (x : Vec d) (i : Fin d) :
    delta (b x) (a x) i = err b x i - err a x i := (diffShift ..).symm

theorem asymmetricLower (a b : Quant d) (x : Vec d) (i : Fin d) :
    mag (err a x i) - mag (err b x i) ≤ mag (delta (b x) (a x) i) := by
  rw [asymmetricGap]
  exact reverseTriangle ..

def two (q r : Quant d) : Quant d := fun x i => q x i + r (delta x (q x)) i

theorem residualInput (q : Quant d) (x : Vec d) (i : Fin d) :
    delta x (q x) i = -err q x i := (negSub ..).symm

theorem residualGap (q r : Quant d) (x : Vec d) (i : Fin d) :
    delta (two q r x) (q x) i = r (delta x (q x)) i := by
  change q x i + _ - q x i = _
  rw [comm, cancel]

theorem residualError (q r : Quant d) (x : Vec d) (i : Fin d) :
    x i - two q r x i = delta x (q x) i - r (delta x (q x)) i := by
  unfold two delta
  rw [sub, negAdd, ← assoc]; rfl

-- A finite sum, with multiplicities allowed.
def sum (f : Fin d → Int) : List (Fin d) → Int
  | [] => 0
  | i :: is => f i + sum f is

theorem sumAdd (f g : Vec d) (is : List (Fin d)) :
    sum (fun i => f i + g i) is = sum f is + sum g is := by
  induction is with
  | nil => rfl
  | cons i is ih => rw [sum, ih, sum, sum, swap]

theorem sumSub (f g : Vec d) (is : List (Fin d)) :
    sum (delta f g) is = sum f is - sum g is := by
  induction is with
  | nil => rfl
  | cons i is ih => rw [sum, ih, sum, sum, diffAdd]; rfl

theorem sumLe (f g : Vec d) (h : ∀ i, f i ≤ g i) (is : List (Fin d)) :
    sum f is ≤ sum g is := by
  induction is with
  | nil => exact reflLe _
  | cons i is ih => rw [sum, sum]; exact addLe (h i) ih

def l1 (x : Vec d) := sum (fun i => mag (x i)) (List.finRange d)

theorem outputJump (a b c : Vec d) :
    l1 (delta b a) - l1 (delta c b) ≤ l1 (delta c a) := by
  unfold l1
  rw [← sumSub]
  apply sumLe
  intro i
  apply move
  apply envelope
  · have u := addLe (lower (c i-b i)) (upper (c i-a i))
    rw [negSub, telescope, comm (mag _)] at u
    exact u
  · have u := addLe (lower (c i-a i)) (upper (c i-b i))
    rw [negSub, telescope, ← negSub (b i)] at u
    exact u
