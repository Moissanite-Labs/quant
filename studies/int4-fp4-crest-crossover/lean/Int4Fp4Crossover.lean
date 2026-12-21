import Init

namespace Crossover

-- Elementary arithmetic with explicit equality proofs.
theorem assoc (x y z : Nat) : x*y*z = x*(y*z) := by
  induction z with
  | zero => rfl
  | succ z ih => rw [Nat.mul_succ, ih, Nat.mul_succ y, Nat.mul_add]

theorem distribute (x y z : Nat) : (x+y)*z = x*z+y*z := by
  rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]

theorem exchange (a b c d : Nat) : a+b+(c+d) = a+c+(b+d) := by
  rw [Nat.add_assoc, Nat.add_left_comm b, ← Nat.add_assoc]

theorem regroup (a b c d : Nat) : a*b*(c*d) = a*c*(b*d) := by
  rw [assoc, ← assoc b, Nat.mul_comm b c, assoc c, ← assoc]

theorem cancel (k : Nat) {a b : Nat} (h : k+a = k+b) : a = b := by
  induction k with
  | zero => rw [Nat.zero_add, Nat.zero_add] at h; exact h
  | succ k ih =>
    rw [Nat.succ_add, Nat.succ_add] at h
    exact ih (Nat.succ.inj h)

theorem gap {a b : Nat} (h : a ≤ b) : ∃ r, b = a+r := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step _ ih =>
    obtain ⟨r, hr⟩ := ih
    exact ⟨r+1, congrArg Nat.succ hr⟩

theorem mulCancel {a b k : Nat} (hk : 0 < k) (h : a*k = b*k) : a = b :=
  Nat.le_antisymm (Nat.le_of_mul_le_mul_right (Nat.le_of_eq h) hk)
    (Nat.le_of_mul_le_mul_right (Nat.le_of_eq h.symm) hk)

def D : Nat := 16144128

theorem discriminant : 38976*38976 = 4*28224*13313+D ∧
    4017*4017 < D ∧ D < 4018*4018 := by decide

-- If p/q were the square root, r = p - 4017q would be a smaller
-- positive denominator and t = Dq - 4017p the new numerator.
theorem irrationalSqrt (q : Nat) (hq : 0 < q) (p : Nat) (h : p*p = D*(q*q)) :
    False := by
  induction q using Nat.strongRecOn generalizing p with
  | ind q ih =>
    have hq2 := Nat.mul_pos hq hq
    have lo : 4017*q < p := by
      apply Nat.lt_of_not_ge
      intro e
      have g := Nat.mul_le_mul e e
      rw [h, regroup] at g
      exact Nat.not_le_of_lt discriminant.2.1 (Nat.le_of_mul_le_mul_right g hq2)
    have hi : p < 4018*q := by
      apply Nat.lt_of_not_ge
      intro e
      have g := Nat.mul_le_mul e e
      rw [h, regroup] at g
      exact Nat.not_le_of_lt discriminant.2.2 (Nat.le_of_mul_le_mul_right g hq2)
    obtain ⟨r, hr⟩ := gap (Nat.le_of_lt lo)
    have rp : 0 < r := by
      cases r with
      | zero => rw [hr] at lo; exact False.elim (Nat.lt_irrefl _ lo)
      | succ n => exact Nat.zero_lt_succ _
    have small : r < q := by
      apply Nat.lt_of_not_ge
      intro e
      apply Nat.not_le_of_lt hi
      rw [hr, show 4018*q = 4017*q+q from Nat.succ_mul 4017 q]
      exact Nat.add_le_add_left e _
    have bound : 4017*p ≤ D*q := by
      apply Nat.le_of_mul_le_mul_right _ hq
      rw [assoc, Nat.mul_comm p q, ← assoc, assoc D, ← h]
      exact Nat.mul_le_mul (Nat.le_of_lt lo) (Nat.le_refl _)
    obtain ⟨t, ht⟩ := gap bound
    have link : t*q = p*r := by
      apply cancel (4017*p*q)
      rw [← distribute, ← ht, assoc, ← h, assoc 4017, Nat.mul_comm p q,
          ← assoc, Nat.mul_comm (4017*q) p, ← Nat.mul_add, ← hr]
    apply ih r small rp t
    apply mulCancel hq2
    rw [regroup t t, link, regroup p r, h, assoc D, Nat.mul_comm (q*q), assoc D]

theorem irrationalCrossover (p q : Nat) (hq : 0 < q) :
    (56448*p - 38976*q)*(56448*p - 38976*q) ≠ D*(q*q) := by
  intro h
  exact irrationalSqrt q hq _ h

def sq (x : Int) := x.natAbs * x.natAbs

theorem cut (x y : Nat) : x+y-x = y ∧ x-(x+y) = 0 := by
  induction x with
  | zero => rw [Nat.zero_add, Nat.zero_sub]; exact ⟨rfl,rfl⟩
  | succ x ih =>
    rw [Nat.succ_add, Nat.succ_sub_succ_eq_sub, Nat.succ_sub_succ_eq_sub]
    exact ih

theorem distSq (x y : Nat) : sq (Int.subNatNat x y) + (x*y+y*x) = x*x+y*y := by
  have up (a b : Nat) : b*b + ((a+b)*a+a*(a+b)) = (a+b)*(a+b)+a*a := by
    rw [distribute a b a, Nat.mul_add a a b, distribute a b (a+b),
        Nat.mul_add a a b, Nat.mul_add b a b]
    have perm (u v w z : Nat) : z+(u+w+(u+v)) = u+v+(w+z)+u := by
      rw [Nat.add_comm (u+w), Nat.add_left_comm, Nat.add_comm w z,
          Nat.add_assoc (u+v), Nat.add_comm u w,
          ← Nat.add_assoc z]
    exact perm _ _ _ _
  cases Nat.le_total y x with
  | inl h =>
    obtain ⟨b,hb⟩ := gap h
    rw [hb]
    unfold Int.subNatNat
    rw [(cut y b).2, (cut y b).1]
    exact up y b
  | inr h =>
    obtain ⟨b,hb⟩ := gap h
    rw [hb, Nat.add_comm (x*x), Nat.add_comm (x*(x+b))]
    unfold Int.subNatNat
    rw [(cut x b).1, (cut x b).2]
    cases b with
    | zero => exact up x 0
    | succ b => exact up x (b+1)

theorem unsignedButterfly (a b : Nat) :
    (a+b)*(a+b) + sq (Int.subNatNat a b) = 2*(a*a+b*b) := by
  rw [distribute, Nat.mul_add a, Nat.mul_add b, Nat.add_comm (b*a),
      exchange, Nat.add_assoc, Nat.add_comm (a*b+b*a), distSq,
      Nat.succ_mul, Nat.one_mul]

theorem butterfly (a b : Int) : sq (a+b) + sq (a-b) = 2*(sq a+sq b) := by
  cases a with
  | ofNat x =>
    cases b with
    | ofNat y =>
      cases y with
      | zero =>
        change x*x+x*x = 2*(x*x+0)
        rw [Nat.succ_mul 1, Nat.one_mul, Nat.add_zero]
      | succ y => exact unsignedButterfly x (y+1)
    | negSucc y =>
      rw [Nat.add_comm]
      exact unsignedButterfly x (y+1)
  | negSucc x =>
    cases b with
    | ofNat y =>
      cases y with
      | zero =>
        change x.succ*x.succ+x.succ*x.succ = 2*(x.succ*x.succ+0)
        rw [Nat.succ_mul 1, Nat.one_mul, Nat.add_zero]
      | succ y =>
        rw [Nat.add_comm, Nat.add_comm (sq (Int.negSucc x))]
        change (x+y).succ.succ*(x+y).succ.succ + _ = _
        rw [Nat.add_comm x y, ← Nat.succ_add y x]
        exact unsignedButterfly (y+1) (x+1)
    | negSucc y =>
      rw [Nat.add_comm (sq (Int.negSucc x))] -- reverse the two inputs
      change (x+y).succ.succ*(x+y).succ.succ + _ = _
      rw [Nat.add_comm x y, ← Nat.succ_add y x]
      exact unsignedButterfly (y+1) (x+1)

def sumSq : List Int → Nat
  | [] => 0
  | x :: xs => sq x + sumSq xs

-- A stage puts the sums in the first half and the differences in the second.
-- Pairing adjacent entries rotates the bit positions once per stage.
def half (f : Int → Int → Int) : List Int → List Int
  | [] => []
  | [a] => [f a 0]
  | a :: b :: xs => f a b :: half f xs

def stage (w : List Int) := half (· + ·) w ++ half (· - ·) w

def H16 (w : List Int) := stage (stage (stage (stage w)))

theorem sumAppend (x y : List Int) : sumSq (x ++ y) = sumSq x + sumSq y := by
  induction x with
  | nil => exact (Nat.zero_add _).symm
  | cons a xs ih =>
    change sq a + sumSq (xs ++ y) = sq a + sumSq xs + sumSq y
    rw [ih, Nat.add_assoc]

theorem halves (w : List Int) :
    sumSq (half (· + ·) w) + sumSq (half (· - ·) w) = 2*sumSq w := by
  induction w using half.induct with
  | case1 => rfl
  | case2 a => exact butterfly a 0
  | case3 a b xs ih =>
    change sq (a+b) + sumSq (half (· + ·) xs) +
      (sq (a-b) + sumSq (half (· - ·) xs)) = 2*(sq a+(sq b+sumSq xs))
    rw [exchange, butterfly, ih, ← Nat.mul_add, Nat.add_assoc]

theorem stageEnergy (w : List Int) : sumSq (stage w) = 2*sumSq w :=
  (sumAppend _ _).trans (halves w)

theorem parseval (w : List Int) : sumSq (H16 w) = 16*sumSq w := by
  unfold H16
  rw [stageEnergy, stageEnergy, stageEnergy, stageEnergy, ← assoc, ← assoc, ← assoc]

-- Nonnegative halves of the symmetric codebooks, in units of 1/168.
-- All midpoints are integral in these units.
def int4 : List Int := [0,24,48,72,96,120,144,168]
def fp4 : List Int := [0,14,28,42,56,84,112,168]
def signedLevels (c : List Int) := (c.tail.reverse.map (· * (-1))) ++ c

theorem codebooks :
    signedLevels int4 = ([-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7] : List Int).map (· * 24) ∧
    signedLevels fp4 = ([-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12] : List Int).map (· * 14) :=
  by decide

-- Signed error times 168. Strict comparison keeps the smaller magnitude on ties.
def residual (c : List Int) (s x : Int) : Int :=
  let z := 168 * (x.natAbs : Int)
  let e := c.foldl (fun best l =>
    let t := z - s*l
    if t.natAbs < best.natAbs then t else best) z
  if x < 0 then -e else e

def errors (c w : List Int) :=
  let peak := w.foldl (fun s x => max s x.natAbs) 0
  w.map (residual c peak)

def err (c w : List Int) := sumSq (errors c w)
def unitSq : Nat := 168*168

def spike : List Int := 12 :: List.replicate 15 1
def ramp : List Int := [7,6,5,4,3,2,1,0,-1,-2,-3,-4,-5,-6,-7,-8]

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

theorem transforms :
    H16 spike = 27 :: List.replicate 15 11 ∧
    H16 ramp = [-8,8,16,0,32,0,0,0,64,0,0,0,0,0,0,0] := by decide

theorem forwardFlip :
    err fp4 spike = 0 ∧ 49*err int4 spike = 375*unitSq ∧
    err fp4 spike < err int4 spike ∧
    49*err int4 (H16 spike) = 240*unitSq ∧ err fp4 (H16 spike) = 60*unitSq ∧
    err int4 (H16 spike) < err fp4 (H16 spike) := by decide

theorem dualInversion :
    49*err int4 ramp = 88*unitSq ∧ 9*err fp4 ramp = 32*unitSq ∧
    err int4 ramp < err fp4 ramp ∧
    9*err fp4 (H16 ramp) = 128*unitSq ∧ 49*err int4 (H16 ramp) = 1408*unitSq ∧
    err fp4 (H16 ramp) < err int4 (H16 ramp) := by decide

-- The Hessian is diagonal. Store just its diagonal entries.
def quadLoss (H dw : List Int) : Int :=
  (List.zipWith (fun h x => h*x*x) H dw).foldl (· + ·) 0

def witness : List Int := [30,25,25,25,25,25,25,25,25,25,25,25,25,25,25,3]
def H : List Int := List.replicate 15 1 ++ [1000000]
def damped20 := H.map (fun h => 20*h+3)
def loss (diag c : List Int) := quadLoss diag (errors c witness)
def scaleSq : Int := (30*168)*(30*168)
def margin (diag : List Int) := loss diag int4 - loss diag fp4

theorem euclidean :
    44100*(err int4 witness : Int) = 431*scaleSq ∧
    1200*(err fp4 witness : Int) = 467*scaleSq ∧
    err int4 witness < err fp4 witness := by decide

theorem hessian :
    882*loss H int4 = 1620007*scaleSq ∧ 6*loss H fp4 = 1669*scaleSq ∧
    loss H fp4 < loss H int4 ∧ 13*loss H fp4 < 2*loss H int4 := by decide

theorem damping :
    441*margin H = 687332*scaleSq ∧
    141120*margin damped20 = 219938209*20*scaleSq ∧
    0 < margin damped20 ∧ margin damped20 < 20*margin H := by decide

structure Cell where
  l : Int
  a : Int
  b : Int

def cells (a : Int) : List Int → List Cell
  | [] => []
  | [l] => [⟨l,a,168⟩]
  | l :: m :: ls =>
    let b := (l+m)/2
    ⟨l,a,b⟩ :: cells b (m :: ls)

def cube (z : Int) := z*z*z

-- Symmetry cancels the factor two. With r=p/q, the integration variable
-- is 168q times the input. Clip each cell to [0,168p] before cubing.
def integral (c : List Int) (p q : Int) : Int :=
  (cells 0 c).foldl (fun acc t =>
    let a := min (168*p) (q*t.a)
    let b := min (168*p) (q*t.b)
    acc + (cube (b-q*t.l) - cube (a-q*t.l))) 0

def denominator (p q : Int) := 3*(168*p)*(168*q)*(168*q)

theorem uniformMSE :
    588*integral int4 1 1 = denominator 1 1 ∧
    1728*integral fp4 1 1 = 7*denominator 1 1 := by decide

theorem uniformRatio :
    7*588 = 4116 ∧ 1*1728 = 1728 ∧ 1728 < 4116 ∧
    4116*144 = 343*1728 ∧ 2*144 < 343 ∧
    144*integral fp4 1 1 = 343*integral int4 1 1 ∧
    2*integral int4 1 1 < integral fp4 1 1 := by decide

-- Coefficients in descending powers of r. On 9/14 < r < 11/14,
-- 108 < 168r < 132. No midpoint may lie strictly inside this interval.
abbrev Poly := Int × Int × Int × Int

def addPoly (p q : Poly) : Poly :=
  (p.1+q.1, p.2.1+q.2.1, p.2.2.1+q.2.2.1, p.2.2.2+q.2.2.2)

def negPoly (p : Poly) : Poly :=
  (-p.1, -p.2.1, -p.2.2.1, -p.2.2.2)

-- Expand (min(b,168r)-l)^3 on this interval.
def boundary (l b : Int) : Poly :=
  if b ≤ 108 then (0,0,0,cube (b-l))
  else (cube 168,-3*168*168*l,3*168*l*l,-cube l)

def piece (c : List Int) : Poly :=
  (cells 0 c).foldl (fun acc t =>
    addPoly acc (addPoly (boundary t.l t.b) (negPoly (boundary t.l t.a)))) (0,0,0,0)

def outside (b : Int) := decide (b ≤ 108 ∨ 132 ≤ b)

theorem activeInterval :
    14*108 = 9*168 ∧ 14*132 = 11*168 ∧
    ((cells 0 int4 ++ cells 0 fp4).all (fun t => outside t.a && outside t.b)) = true :=
  by decide

-- FP4 minus INT4. Divide the primitive cell sum by 3*168^3*r for MSE.
def Q (p q : Int) := 28224*p*p - 38976*p*q + 13313*q*q

theorem polynomial :
    addPoly (piece fp4) (negPoly (piece int4)) =
      (0,24*28224,-24*38976,24*13313) ∧
    2*28224 = 56448 ∧ 2*38976 = 77952 ∧ 2*13313 = 26626 := by decide

-- In Z[s]/(s²-D) both coefficients of v² Q((u+s)/v,1) vanish.
def u : Int := 38976
def v : Int := 56448

theorem surdRoot :
    Q u v + 28224*(D : Int) = 0 ∧ 2*28224*u - 38976*v = 0 := by decide

-- Compare p/q with (u+sqrt D)/v by moving the rational term and squaring.
def below (p q : Int) : Prop :=
  p*v-q*u < 0 ∨ (p*v-q*u)*(p*v-q*u) < q*q*(D : Int)
def above (p q : Int) : Prop :=
  0 < p*v-q*u ∧ q*q*(D : Int) < (p*v-q*u)*(p*v-q*u)

theorem bracket :
    9*1000 < 761*14 ∧ 762*14 < 11*1000 ∧
    below 761 1000 ∧ above 762 1000 ∧
    Q 761 1000 < 0 ∧ 0 < Q 762 1000 ∧
    integral fp4 761 1000 < integral int4 761 1000 ∧
    integral int4 762 1000 < integral fp4 762 1000 := by
  unfold below above
  decide

-- The second radius lies beyond 11/14, so use the clipped integral again.
theorem bulkFlip :
    below 2 3 ∧ above 4 5 ∧
    integral fp4 2 3 < integral int4 2 3 ∧
    integral int4 4 5 < integral fp4 4 5 := by
  unfold below above
  decide

#print axioms assoc
#print axioms distribute
#print axioms exchange
#print axioms regroup
#print axioms cancel
#print axioms gap
#print axioms mulCancel
#print axioms discriminant
#print axioms irrationalSqrt
#print axioms irrationalCrossover
#print axioms cut
#print axioms distSq
#print axioms unsignedButterfly
#print axioms butterfly
#print axioms sumAppend
#print axioms halves
#print axioms stageEnergy
#print axioms parseval
#print axioms codebooks
#print axioms transforms
#print axioms forwardFlip
#print axioms dualInversion
#print axioms euclidean
#print axioms hessian
#print axioms damping
#print axioms uniformMSE
#print axioms uniformRatio
#print axioms activeInterval
#print axioms polynomial
#print axioms surdRoot
#print axioms bracket
#print axioms bulkFlip

end Crossover
