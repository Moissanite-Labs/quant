prelude
import Init.Data.Nat.Basic
import Init.Data.Int.Basic

/- All denominators are cleared before comparison. A signed numerator is a pair
   (p,n) representing p - n. No reduced representation is required. -/
namespace LoopCertificates

structure Signed where
  p : Nat
  n : Nat

theorem regroup (a b c d : Nat) : a + b + (c + d) = a + c + (b + d) := by
  rw [← Nat.add_assoc, Nat.add_right_comm a b c, Nat.add_assoc]

theorem cancelLe (k i j : Nat) : k + i ≤ k + j → i ≤ j := by
  induction k with
  | zero =>
    rw [Nat.zero_add, Nat.zero_add]
    exact fun h => h
  | succ k ih =>
    rw [Nat.succ_add, Nat.succ_add]
    exact fun h => ih (Nat.le_of_succ_le_succ h)

section Calibration

/- A symmetric form on error vectors encoded with componentwise addition.
   For signed inner products, group like-sign products into the positive
   form and opposite-sign products into the negative form. -/
variable {V : Type} {add : V → V → V}

structure Form (add : V → V → V) where
  eval : V → V → Nat
  symmetric : ∀ x y, eval x y = eval y x
  linear : ∀ x y z, eval x (add y z) = eval x y + eval x z

def combine (f g : Form add) (weight : Nat) : Form add where
  eval x y := f.eval x y + weight * g.eval x y
  symmetric x y := by rw [f.symmetric x y, g.symmetric x y]
  linear x y z := by
    rw [f.linear, g.linear, Nat.mul_add]
    exact regroup _ _ _ _

def dual (first second ridge : Form add) (gamma a : Nat) :=
  combine (combine first second gamma) ridge a

theorem dualObjective (first second ridge : Form add) (gamma a : Nat) (x : V) :
    (dual first second ridge gamma a).eval x x =
      first.eval x x + gamma * second.eval x x + a * ridge.eval x x := rfl

def gap (f : Form add) (x d : V) :=
  f.eval x d + f.eval x d + f.eval d d

theorem quadraticShift (f : Form add) (x d : V) :
    f.eval (add x d) (add x d) = f.eval x x + gap f x d := by
  rw [f.linear, f.symmetric (add x d) x, f.symmetric (add x d) d,
      f.linear, f.linear, f.symmetric d x]
  unfold gap
  rw [Nat.add_assoc, Nat.add_assoc (f.eval x d)]

def noWorse (p n : Form add) (x y : V) :=
  p.eval x x + n.eval y y ≤ p.eval y y + n.eval x x

/- The codebook is represented by the legal displacements from x. This
   certificate works for any subset, including coupled or tied rows. -/
theorem globalMinimum (p n : Form add) (x : V) (legal : V → Prop) :
    (∀ d, legal d → noWorse p n x (add x d)) ↔
    (∀ d, legal d → gap n x d ≤ gap p x d) := by
  have shift (d : V) : noWorse p n x (add x d) ↔ gap n x d ≤ gap p x d := by
    unfold noWorse
    rw [quadraticShift, quadraticShift, ← Nat.add_assoc, Nat.add_right_comm _ (gap p x d)]
    exact ⟨cancelLe _ _ _, fun h => Nat.add_le_add_left h _⟩
  exact ⟨fun h d hd => (shift d).mp (h d hd), fun h d hd => (shift d).mpr (h d hd)⟩

theorem strictImprovement (p n : Form add) (x d : V) (h : gap p x d < gap n x d) :
    p.eval (add x d) (add x d) + n.eval x x <
      p.eval x x + n.eval (add x d) (add x d) := by
  rw [quadraticShift, quadraticShift, Nat.add_right_comm _ (gap p x d), ← Nat.add_assoc]
  exact Nat.add_lt_add_left h _

end Calibration

/- Finite, kernel-reduced searches over unsigned code indices. -/
def below (P : Nat → Prop) [∀ i, Decidable (P i)] :
    (n : Nat) → Decidable (∀ i, i < n → P i)
  | 0 => isTrue (fun i h => False.elim (Nat.not_lt_zero i h))
  | n + 1 =>
    match below P n, (inferInstance : Decidable (P n)) with
    | isFalse h, _ => isFalse (fun hp => h (fun i hi => hp i (Nat.lt_succ_of_lt hi)))
    | isTrue _, isFalse h => isFalse (fun hp => h (hp n (Nat.lt_succ_self n)))
    | isTrue h, isTrue k => isTrue (fun i hi =>
        (Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi)).elim (h i) (fun he => he.symm ▸ k))

local instance (n : Nat) (P : Nat → Prop) [∀ i, Decidable (P i)] :
    Decidable (∀ i, i < n → P i) := below P n

def square (x : Int) := x * x

/- Both grids start at -2. Error coordinates use units of 1/16.
   Counts u and v select copies of the first and second activation. -/
def raw (u v : Int) (x y : Int) :=
  u * square (2 * x + y) + v * square (x + 3 * y)

def measure (f : Int → Int → Int) (step i j : Nat) :=
  f (Int.ofNat (step * i) - 37) (Int.ofNat (step * j) - 38)

def loss (step : Nat) (u v : Int) :=
  measure (fun x y => 16 * raw u v x y + (square x + square y)) step

theorem twoBitMinimum : ∀ i, i < 4 → ∀ j, j < 4 →
    ((i = 3 ∧ j = 2) ∨ loss 16 1 1 3 2 < loss 16 1 1 i j) ∧
    ((i = 2 ∧ j = 3) ∨ loss 16 1 0 2 3 < loss 16 1 0 i j) ∧
    ((i = 2 ∧ j = 3) ∨ loss 16 2 0 2 3 < loss 16 2 0 i j) ∧
    ((i = 2 ∧ j = 2) ∨ loss 16 0 0 2 2 < loss 16 0 0 i j) := by decide

theorem threeBitMinimum : ∀ i, i < 8 → ∀ j, j < 8 →
    ((i = 4 ∧ j = 5) ∨ loss 8 1 1 4 5 < loss 8 1 1 i j) ∧
    ((i = 5 ∧ j = 4) ∨ loss 8 1 0 5 4 < loss 8 1 0 i j) ∧
    ((i = 5 ∧ j = 4) ∨ loss 8 2 0 5 4 < loss 8 2 0 i j) ∧
    ((i = 5 ∧ j = 5) ∨ loss 8 0 0 5 5 < loss 8 0 0 i j) := by decide

def frozen := measure (raw 1 1)

theorem twoBitReduction :
    4 * frozen 16 3 2 < 3 * frozen 16 2 3 ∧
    4 * frozen 16 3 2 < 3 * frozen 16 2 2 := by decide

theorem threeBitReduction :
    4 * frozen 8 4 5 < 3 * frozen 8 5 4 ∧
    4 * frozen 8 4 5 < 3 * frozen 8 5 5 := by decide

/- The second call now consumes the quantised first output. The other
   weight row (0,3) has no error. Squared errors use units of 1/65536. -/
def rollout := measure fun x y =>
  let first := 2 * x + y
  square (16 * first) + square (16 * (x + 3 * y) + (x + 5) * first)

theorem rolloutReduction :
    4 * rollout 16 3 2 < 3 * rollout 16 2 3 ∧
    4 * rollout 16 3 2 < 3 * rollout 16 2 2 ∧
    4 * rollout 8 4 5 < 3 * rollout 8 5 4 ∧
    4 * rollout 8 4 5 < 3 * rollout 8 5 5 := by decide

section Mixing

inductive Port | a | b | c | d
open Port
abbrev Row := Port → Nat
abbrev Matrix := Port → Row
abbrev Streams := Port → Signed

def mass (x : Row) := x a + x b + (x c + x d)
def DoublyStochastic (m : Matrix) (den : Nat) :=
  0 < den ∧ (∀ i, mass (m i) = den) ∧ (∀ j, mass (fun i => m i j) = den)

def dot (w x : Row) := mass (fun j => w j * x j)
def applyMix (m : Matrix) (x : Streams) : Streams := fun i =>
  ⟨dot (m i) (fun j => (x j).p), dot (m i) (fun j => (x j).n)⟩

def larger (i j : Nat) := if i ≤ j then j else i

theorem largerLe (i j k : Nat) : larger i j ≤ k ↔ i ≤ k ∧ j ≤ k := by
  unfold larger
  cases (inferInstance : Decidable (i ≤ j)) with
  | isTrue h =>
    rw [ite_eq_left h]
    exact ⟨fun l => ⟨Nat.le_trans h l, l⟩, fun l => l.right⟩
  | isFalse h =>
    rw [ite_eq_right h]
    exact ⟨fun l => ⟨l, Nat.le_trans (Nat.le_of_not_le h) l⟩, fun l => l.left⟩

theorem subLe (i j k : Nat) : i - j ≤ k ↔ i ≤ j + k := by
  induction j generalizing i with
  | zero => rw [Nat.zero_add, Nat.sub_zero]
  | succ j ih =>
    cases i with
    | zero =>
      rw [Nat.zero_sub]
      exact ⟨fun _ => Nat.zero_le _, fun _ => Nat.zero_le _⟩
    | succ i =>
      rw [Nat.succ_sub_succ, Nat.succ_add]
      exact ⟨fun h => Nat.succ_le_succ ((ih i).mp h),
             fun h => (ih i).mpr (Nat.le_of_succ_le_succ h)⟩

def magnitude (x : Signed) := larger (x.p - x.n) (x.n - x.p)
def normInf (x : Streams) :=
  larger (larger (magnitude (x a)) (magnitude (x b)))
         (larger (magnitude (x c)) (magnitude (x d)))

theorem normBound (x : Streams) (k : Nat) :
    normInf x ≤ k ↔ ∀ i, (x i).p ≤ (x i).n + k ∧ (x i).n ≤ (x i).p + k := by
  have absLe (i : Port) :
      magnitude (x i) ≤ k ↔ (x i).p ≤ (x i).n + k ∧ (x i).n ≤ (x i).p + k :=
    ⟨fun h =>
      let h' := (largerLe _ _ _).mp h
      ⟨(subLe _ _ _).mp h'.left, (subLe _ _ _).mp h'.right⟩,
     fun h => (largerLe _ _ _).mpr ⟨(subLe _ _ _).mpr h.left, (subLe _ _ _).mpr h.right⟩⟩
  constructor
  case mp =>
    intro h i
    have both := (largerLe _ _ _).mp h
    have ab := (largerLe _ _ _).mp both.left
    have cd := (largerLe _ _ _).mp both.right
    cases i with
    | a => exact (absLe a).mp ab.left
    | b => exact (absLe b).mp ab.right
    | c => exact (absLe c).mp cd.left
    | d => exact (absLe d).mp cd.right
  case mpr =>
    intro h
    exact (largerLe _ _ _).mpr
      ⟨(largerLe _ _ _).mpr ⟨(absLe a).mpr (h a), (absLe b).mpr (h b)⟩,
       (largerLe _ _ _).mpr ⟨(absLe c).mpr (h c), (absLe d).mpr (h d)⟩⟩

theorem dotBound (w x y : Row) (k : Nat) (h : ∀ j, x j ≤ y j + k) :
    dot w x ≤ dot w y + mass w * k := by
  have term (j : Port) : w j * x j ≤ w j * y j + k * w j := by
    rw [Nat.mul_comm k, ← Nat.mul_add]
    exact Nat.mul_le_mul_left _ (h j)
  rw [Nat.mul_comm (mass w)]
  unfold dot mass
  rw [Nat.mul_add k, Nat.mul_add k, Nat.mul_add k]
  rw [regroup (w a * y a + w b * y b), regroup (w a * y a), regroup (w c * y c)]
  exact Nat.add_le_add (Nat.add_le_add (term a) (term b)) (Nat.add_le_add (term c) (term d))

theorem rowContraction (m : Matrix) (den : Nat) (x : Streams)
    (h : ∀ i, mass (m i) ≤ den) : normInf (applyMix m x) ≤ den * normInf x := by
  apply (normBound _ _).mpr
  intro i
  have bound := (normBound x _).mp (Nat.le_refl _)
  have extend (u v : Row) (hv : ∀ j, u j ≤ v j + normInf x) :
      dot (m i) u ≤ dot (m i) v + den * normInf x :=
    Nat.le_trans (dotBound _ _ _ _ hv)
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (h i)) _)
  exact ⟨extend (fun j => (x j).p) (fun j => (x j).n) (fun j => (bound j).left),
         extend (fun j => (x j).n) (fun j => (x j).p) (fun j => (bound j).right)⟩

theorem birkhoffContraction (m : Matrix) (den : Nat) (x : Streams)
    (h : DoublyStochastic m den) : normInf (applyMix m x) ≤ den * normInf x :=
  rowContraction _ _ x (fun i => Nat.le_of_eq (h.right.left i))

def transpose (m : Matrix) : Matrix := fun i j => m j i

theorem transposedContraction (m : Matrix) (den : Nat) (x : Streams)
    (h : DoublyStochastic m den) : normInf (applyMix (transpose m) x) ≤ den * normInf x :=
  birkhoffContraction _ _ x ⟨h.left, h.right.right, h.right.left⟩

/- Each step may change both the mixer and its denominator. -/
def runMix (m : Nat → Matrix) (x : Streams) : Nat → Streams
  | 0 => x
  | n + 1 => applyMix (m n) (runMix m x n)

def scaleBound (den : Nat → Nat) (k : Nat) : Nat → Nat
  | 0 => k
  | n + 1 => den n * scaleBound den k n

theorem switchedContraction (m : Nat → Matrix) (den : Nat → Nat) (x : Streams)
    (h : ∀ n, DoublyStochastic (m n) (den n)) (t : Nat) :
    normInf (runMix m x t) ≤ scaleBound den (normInf x) t := by
  induction t with
  | zero => exact Nat.le_refl _
  | succ t ih => exact Nat.le_trans (birkhoffContraction _ _ _ (h t)) (Nat.mul_le_mul_left _ ih)

/- Circulant with first row [u,v,v,w], in units of 1/1024. -/
def circ (u v w : Nat) : Matrix
  | a, a | b, b | c, c | d, d => u
  | a, d | b, a | c, b | d, c => w
  | _, _ => v

def rounded : Matrix := fun i j => ((circ 301 254 215 i j + 21) / 43) * 43
def repaired : Matrix := fun i j => rounded i j - 2
def ones : Streams := fun _ => ⟨1, 0⟩

theorem originalMixer : DoublyStochastic (circ 301 254 215) 1024 :=
  ⟨by decide, fun i => by cases i <;> rfl, fun i => by cases i <;> rfl⟩

theorem roundedViolation :
    1024 * normInf ones < normInf (applyMix rounded ones) ∧
    normInf (applyMix rounded ones) = 1032 := by decide

theorem repairedMixer : DoublyStochastic repaired 1024 :=
  ⟨by decide, fun i => by cases i <;> rfl, fun i => by cases i <;> rfl⟩

theorem guarded (x : Streams) : normInf (applyMix repaired x) ≤ 1024 * normInf x :=
  birkhoffContraction _ _ _ repairedMixer

/- Signed byte codes from the six-bit stress input. Half precision has
   spacing 1/524288 in the binade of this block scale. -/
def bytes : Matrix
  | a, a => 127 | a, b => 120 | a, c => 118 | a, d => 122
  | b, b => 123 | b, _ => 121
  | c, a => 117 | c, c => 126 | c, _ => 122
  | d, a => 121 | d, _ => 122

def block (scale : Nat) : Matrix := fun i j => scale * bytes i j

theorem byteGuard (x : Streams) :
    normInf (applyMix (block 1076) x) ≤ 524288 * normInf x ∧
    normInf (applyMix (transpose (block 1076)) x) ≤ 524288 * normInf x ∧
    524288 * normInf ones < normInf (applyMix (block 1077) ones) :=
  ⟨rowContraction _ _ x (fun i => by cases i <;> decide),
   rowContraction _ _ x (fun i => by cases i <;> decide), by decide⟩

end Mixing

section Feedback

def Same (x y : Signed) := x.p + y.n = y.p + x.n
def plus (x y : Signed) : Signed := ⟨x.p + y.p, x.n + y.n⟩
def scaled (k : Nat) (x : Signed) : Signed := ⟨k * x.p, k * x.n⟩
def residual (h q : Signed) : Signed := ⟨h.p + q.n, h.n + q.p⟩

theorem scaledPlus (k : Nat) (x y : Signed) :
    scaled k (plus x y) = plus (scaled k x) (scaled k y) := by
  unfold scaled plus
  rw [Nat.mul_add, Nat.mul_add]

theorem plusSwap (x y z : Signed) : plus (plus x y) z = plus (plus x z) y := by
  unfold plus
  rw [Nat.add_right_comm x.p, Nat.add_right_comm x.n]

theorem shifted {x y : Signed} (z : Signed) (h : Same x y) :
    Same (plus x z) (plus y z) := by
  change x.p + z.p + (y.n + z.n) = y.p + z.p + (x.n + z.n)
  rw [regroup x.p, regroup y.p, h]

theorem rescaled {x y : Signed} (k : Nat) (h : Same x y) : Same (scaled k x) (scaled k y) := by
  change k * x.p + k * y.n = k * y.p + k * x.n
  rw [← Nat.mul_add, ← Nat.mul_add, h]

theorem recover {h s : Signed} (q : Signed) (eq : Same h s) :
    Same (plus q (residual h q)) s := by
  change q.p + (h.p + q.n) + s.n = s.p + (q.n + (h.n + q.p))
  rw [Nat.add_left_comm q.p h.p, Nat.add_right_comm h.p, eq,
      Nat.add_assoc s.p, Nat.add_comm q.p q.n, Nat.add_left_comm h.n]

/- At a given step b is the effective state gain and a the feedback gain.
   A common denominator is absorbed into the output scale and the drive. -/
def feedback (b a : Nat) (q r u : Signed) :=
  plus (plus (scaled b q) (scaled a r)) u

/- h' + b r = (b h + u) + a r. This exposes the uncompensated
   (a - b) r term on a coordinate affected by a rank-one update. -/
theorem feedbackIdentity (b a : Nat) (h q u : Signed) :
    Same (plus (feedback b a q (residual h q) u) (scaled b (residual h q)))
         (plus (plus (scaled b h) u) (scaled a (residual h q))) := by
  unfold feedback
  rw [plusSwap _ u, plusSwap (scaled b q), plusSwap _ u, ← scaledPlus]
  exact shifted u (shifted _ (rescaled b (recover q (Eq.refl _))))

/- The quantiser may change at every step. With a matched gain all the
   pre-store states agree, hence the stored error is just -r_t. -/
theorem telescoping (h s q drive : Nat → Signed) (gain : Nat → Nat)
    (init : Same (h 0) (s 0))
    (ideal : ∀ t, s (t + 1) = plus (scaled (gain t) (s t)) (drive t))
    (step : ∀ t, h (t + 1) = feedback (gain t) (gain t) (q t) (residual (h t) (q t)) (drive t))
    (t : Nat) : Same (h t) (s t) ∧ Same (plus (q t) (residual (h t) (q t))) (s t) := by
  induction t with
  | zero => exact ⟨init, recover _ init⟩
  | succ t ih =>
    have eq : Same (h (t + 1)) (s (t + 1)) := by
      rw [step t, ideal t]
      unfold feedback
      rw [← scaledPlus]
      exact shifted _ (rescaled _ ih.right)
    exact ⟨eq, recover _ eq⟩

end Feedback

section Layout

def lane (v : Nat) := v % 16
def bank (v : Nat) := v / 16

theorem moduloInverse : ∀ v, v < 32 → lane v < 16 ∧ bank v < 2 ∧
    lane v + 16 * bank v = v := by decide

theorem noAlias {v w : Nat} (hv : v < 32) (hw : w < 32)
    (hl : lane v = lane w) (hb : bank v = bank w) : v = w := by
  have ev := (moduloInverse v hv).right.right
  rw [hl, hb] at ev
  exact ev.symm.trans (moduloInverse w hw).right.right

theorem contiguousMismatch : ∀ v, v < 32 → (lane v = v / 2 ↔ v = 0 ∨ v = 31) := by decide

/- Indices are ordered by contract. The payload can be an arbitrary
   immutable byte sequence, or its digest. -/
variable {Payload : Type}

def swap (base policy : Nat → Payload) (i : Nat) :=
  if 811 ≤ i ∧ i < 911 then policy i else base i

theorem partition : 30 * 2 + 10 * 4 = 100 ∧ 811 + 100 = 911 := by decide

theorem baseUnchanged (base policy : Nat → Payload) (i : Nat) (hi : i < 811) :
    swap base policy i = base i := by
  unfold swap
  rw [ite_eq_right (fun h => Nat.not_le_of_lt hi h.left)]

theorem policyReplaced (base policy : Nat → Payload) (i : Nat) (hi : i < 100) :
    swap base policy (811 + i) = policy (811 + i) := by
  unfold swap
  rw [ite_eq_left (And.intro (Nat.le_add_right 811 i) (Nat.add_lt_add_left hi 811))]

theorem swapComposition (base first second : Nat → Payload) (i : Nat) :
    swap (swap base first) second i = swap base second i := by
  unfold swap
  cases (inferInstance : Decidable (811 ≤ i ∧ i < 911)) with
  | isTrue h => rw [ite_eq_left h, ite_eq_left h]
  | isFalse h => rw [ite_eq_right h, ite_eq_right h, ite_eq_right h]

end Layout

#print axioms regroup
#print axioms cancelLe
#print axioms dualObjective
#print axioms quadraticShift
#print axioms globalMinimum
#print axioms strictImprovement
#print axioms twoBitMinimum
#print axioms threeBitMinimum
#print axioms twoBitReduction
#print axioms threeBitReduction
#print axioms rolloutReduction
#print axioms largerLe
#print axioms subLe
#print axioms normBound
#print axioms dotBound
#print axioms rowContraction
#print axioms birkhoffContraction
#print axioms transposedContraction
#print axioms switchedContraction
#print axioms originalMixer
#print axioms roundedViolation
#print axioms repairedMixer
#print axioms guarded
#print axioms byteGuard
#print axioms scaledPlus
#print axioms plusSwap
#print axioms shifted
#print axioms rescaled
#print axioms recover
#print axioms feedbackIdentity
#print axioms telescoping
#print axioms moduloInverse
#print axioms noAlias
#print axioms contiguousMismatch
#print axioms partition
#print axioms baseUnchanged
#print axioms policyReplaced
#print axioms swapComposition

end LoopCertificates
