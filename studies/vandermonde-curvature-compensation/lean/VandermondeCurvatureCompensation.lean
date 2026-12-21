prelude
import Init.Data.Int.Basic

namespace Vandermonde

/- Integer arithmetic adapted from the neighboring PcWscFirewallCert study.
   Keeping the proofs local avoids dependencies on extensionality. -/
theorem nat_zero_sub : ∀ (m : Nat), 0 - m = 0
  | 0 => rfl
  | m + 1 => by rw [Nat.sub_succ, nat_zero_sub m]; rfl

theorem nat_succ_sub_succ : ∀ (n m : Nat), (n + 1) - (m + 1) = n - m
  | _, 0 => rfl
  | n, m + 1 => by
      rw [Nat.sub_succ, Nat.sub_succ]
      exact congrArg Nat.pred (nat_succ_sub_succ n m)

theorem nat_le_of_succ_le_succ {m n : Nat} (h : m.succ ≤ n.succ) : m ≤ n :=
  match h with
  | Nat.le.refl => Nat.le.refl
  | Nat.le.step h' => Nat.le_trans (Nat.le_succ_of_le (Nat.le_refl m)) h'

theorem nat_add_left_cancel : ∀ (k a b : Nat), k + a = k + b → a = b
  | 0, _, _, h => by rw [Nat.zero_add, Nat.zero_add] at h; exact h
  | k + 1, a, b, h => by
      rw [Nat.succ_add, Nat.succ_add] at h
      exact nat_add_left_cancel k a b (Nat.succ.inj h)

theorem nat_sub_add_cancel : ∀ (n m : Nat), m ≤ n → (n - m) + m = n
  | n, 0, _ => by rw [Nat.sub_zero, Nat.add_zero]
  | 0, _ + 1, h => nomatch h
  | n + 1, m + 1, h => by
      rw [nat_succ_sub_succ, Nat.add_succ]
      exact congrArg Nat.succ (nat_sub_add_cancel n m (nat_le_of_succ_le_succ h))

theorem nat_right_distrib (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm, Nat.left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | 0, b, c => by rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]
  | a + 1, b, c => by
      rw [Nat.succ_mul, nat_right_distrib, Nat.succ_mul, nat_mul_assoc a b c]

theorem int_subNatNat_zero_right (m : Nat) : Int.subNatNat m 0 = Int.ofNat m := by
  unfold Int.subNatNat
  rw [nat_zero_sub, Nat.sub_zero]

theorem int_subNatNat_zero_left : ∀ (n : Nat), Int.subNatNat 0 n = Int.negOfNat n
  | 0 => rfl
  | _ + 1 => rfl

theorem int_subNatNat_succ_succ (m n : Nat) :
    Int.subNatNat (m + 1) (n + 1) = Int.subNatNat m n := by
  unfold Int.subNatNat
  rw [nat_succ_sub_succ, nat_succ_sub_succ]

theorem int_negOfNat_zero : Int.negOfNat 0 = 0 := rfl
theorem int_ofNat_succ_add_neg_one (n : Nat) : Int.ofNat (n + 1) + (-1) = Int.ofNat n := by
  change Int.subNatNat (n + 1) 1 = Int.ofNat n
  rw [int_subNatNat_succ_succ, int_subNatNat_zero_right]

theorem int_add_zero (x : Int) : x + 0 = x := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.add_zero n)
  | negSucc _ => rfl

theorem int_zero_add (x : Int) : 0 + x = x := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.zero_add n)
  | negSucc _ => rfl

theorem int_succ_pred (x : Int) : (x + (-1)) + 1 = x := by
  cases x with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ k => rw [int_ofNat_succ_add_neg_one]; rfl
  | negSucc _ => rfl

theorem int_pred_succ (x : Int) : (x + 1) + (-1) = x := by
  cases x with
  | ofNat n => exact int_ofNat_succ_add_neg_one n
  | negSucc n =>
      cases n with
      | zero => rfl
      | succ _ => rfl

theorem int_subNatNat_succ_left : ∀ (m n : Nat),
    Int.subNatNat (m + 1) n = Int.subNatNat m n + 1
  | m, 0 => by rw [int_subNatNat_zero_right, int_subNatNat_zero_right]; rfl
  | 0, n + 1 => by
      rw [int_subNatNat_succ_succ, int_subNatNat_zero_left, int_subNatNat_zero_left]
      cases n with
      | zero => rfl
      | succ _ => rfl
  | m + 1, n + 1 => by
      rw [int_subNatNat_succ_succ, int_subNatNat_succ_succ]
      exact int_subNatNat_succ_left m n

theorem int_subNatNat_succ_right : ∀ (m n : Nat),
    Int.subNatNat m (n + 1) = Int.subNatNat m n + (-1)
  | 0, n => by
      rw [int_subNatNat_zero_left, int_subNatNat_zero_left]
      cases n with
      | zero => rfl
      | succ _ => rfl
  | m + 1, 0 => by
      rw [int_subNatNat_succ_succ, int_subNatNat_zero_right, int_subNatNat_zero_right]
      exact (int_ofNat_succ_add_neg_one m).symm
  | m + 1, n + 1 => by
      rw [int_subNatNat_succ_succ, int_subNatNat_succ_succ]
      exact int_subNatNat_succ_right m n

theorem int_add_succ_right (x y : Int) : x + (y + 1) = (x + y) + 1 := by
  cases x with
  | ofNat m =>
      cases y with
      | ofNat n => exact congrArg Int.ofNat (Nat.add_succ m n)
      | negSucc n =>
          cases n with
          | zero =>
              change Int.ofNat m + 0 = Int.subNatNat m 1 + 1
              rw [int_add_zero]
              have h := int_subNatNat_succ_right m 0
              rw [int_subNatNat_zero_right] at h
              rw [h, int_succ_pred]
          | succ k =>
              change Int.subNatNat m (k + 1) = Int.subNatNat m (k + 2) + 1
              rw [int_subNatNat_succ_right m (k + 1), int_succ_pred]
  | negSucc m =>
      cases y with
      | ofNat n => exact int_subNatNat_succ_left n (m + 1)
      | negSucc n =>
          cases n with
          | zero =>
              change Int.negSucc m + 0 = Int.negSucc (m + 1) + 1
              rw [int_add_zero]; rfl
          | succ k =>
              change Int.negSucc (m + k).succ = Int.negSucc (m + (k + 1)).succ + 1
              rw [Nat.add_succ]; rfl

theorem int_add_pred_right (x y : Int) : x + (y + (-1)) = (x + y) + (-1) := by
  have h := int_add_succ_right x (y + (-1))
  rw [int_succ_pred] at h
  have h2 := congrArg (fun z : Int => z + (-1)) h
  rw [int_pred_succ] at h2
  exact h2.symm

theorem int_ind {P : Int → Prop}
    (h0 : P 0)
    (hsucc : ∀ x, P x → P (x + 1))
    (hpred : ∀ x, P x → P (x + (-1))) : ∀ x, P x := by
  intro x
  cases x with
  | ofNat n =>
      induction n with
      | zero => exact h0
      | succ k ih => exact hsucc (Int.ofNat k) ih
  | negSucc n =>
      induction n with
      | zero => exact hpred 0 h0
      | succ k ih => exact hpred (Int.negSucc k) ih

theorem int_add_assoc (x y z : Int) : (x + y) + z = x + (y + z) :=
  int_ind (P := fun z => (x + y) + z = x + (y + z))
    (by rw [int_add_zero, int_add_zero])
    (fun _ ih => by rw [int_add_succ_right, int_add_succ_right, int_add_succ_right, ih])
    (fun _ ih => by rw [int_add_pred_right, int_add_pred_right, int_add_pred_right, ih])
    z

theorem int_succ_add_left (x y : Int) : (x + 1) + y = (x + y) + 1 :=
  int_ind (P := fun y => (x + 1) + y = (x + y) + 1)
    (by rw [int_add_zero, int_add_zero])
    (fun _ ih => by rw [int_add_succ_right, int_add_succ_right, ih])
    (fun _ ih => by rw [int_add_pred_right, int_add_pred_right, ih, int_pred_succ, int_succ_pred])
    y

theorem int_pred_add_left (x y : Int) : (x + (-1)) + y = (x + y) + (-1) :=
  int_ind (P := fun y => (x + (-1)) + y = (x + y) + (-1))
    (by rw [int_add_zero, int_add_zero])
    (fun _ ih => by rw [int_add_succ_right, int_add_succ_right, ih, int_succ_pred, int_pred_succ])
    (fun _ ih => by rw [int_add_pred_right, int_add_pred_right, ih])
    y

theorem int_add_comm (x y : Int) : x + y = y + x :=
  int_ind (P := fun y => x + y = y + x)
    (by rw [int_add_zero, int_zero_add])
    (fun _ ih => by rw [int_add_succ_right, int_succ_add_left, ih])
    (fun _ ih => by rw [int_add_pred_right, int_pred_add_left, ih])
    y

theorem int_add_left_comm (a b c : Int) : a + (b + c) = b + (a + c) := by
  rw [← int_add_assoc, int_add_comm a b, int_add_assoc]

theorem int_neg_succ (x : Int) : -(x + 1) = (-x) + (-1) := by
  cases x with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ _ => rfl
  | negSucc n =>
      cases n with
      | zero => rfl
      | succ k =>
          change -(Int.negSucc k) = Int.ofNat (k + 2) + (-1)
          rw [int_ofNat_succ_add_neg_one]; rfl

theorem int_neg_pred (x : Int) : -(x + (-1)) = (-x) + 1 := by
  cases x with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ k =>
          rw [int_ofNat_succ_add_neg_one]
          cases k with
          | zero => rfl
          | succ _ => rfl
  | negSucc _ => rfl

theorem int_add_right_neg (x : Int) : x + (-x) = 0 :=
  int_ind (P := fun x => x + (-x) = 0)
    rfl
    (fun _ ih => by rw [int_neg_succ, int_succ_add_left, int_add_pred_right, int_succ_pred, ih])
    (fun _ ih => by rw [int_neg_pred, int_pred_add_left, int_add_succ_right, int_pred_succ, ih])
    x

theorem int_add_left_neg (x : Int) : (-x) + x = 0 := by
  rw [int_add_comm]; exact int_add_right_neg x

theorem int_neg_neg (x : Int) : -(-x) = x := by
  cases x with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ _ => rfl
  | negSucc _ => rfl

theorem int_neg_add (x y : Int) : -(x + y) = (-x) + (-y) :=
  int_ind (P := fun y => -(x + y) = (-x) + (-y))
    (by rw [int_add_zero]; change -x = (-x) + 0; rw [int_add_zero])
    (fun _ ih => by rw [int_add_succ_right, int_neg_succ, int_neg_succ, int_add_pred_right, ih])
    (fun _ ih => by rw [int_add_pred_right, int_neg_pred, int_neg_pred, int_add_succ_right, ih])
    y

theorem int_sub_def (x y : Int) : x - y = x + (-y) := rfl

theorem int_sub_self (x : Int) : x - x = 0 := int_add_right_neg x

theorem int_add_sub_cancel (x y : Int) : (x + y) - y = x := by
  rw [int_sub_def, int_add_assoc, int_add_right_neg, int_add_zero]

theorem int_add_sub_add (a b c d : Int) : (a - b) + (c - d) = (a + c) - (b + d) := by
  rw [int_sub_def, int_sub_def, int_sub_def, int_neg_add,
      int_add_assoc, int_add_left_comm (-b) c (-d), ← int_add_assoc, int_add_assoc]

theorem int_mul_zero (x : Int) : x * 0 = 0 := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.mul_zero n)
  | negSucc n => change Int.negOfNat ((n + 1) * 0) = 0; rw [Nat.mul_zero]; rfl

theorem int_zero_mul (x : Int) : 0 * x = 0 := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.zero_mul n)
  | negSucc n => change Int.negOfNat (0 * (n + 1)) = 0; rw [Nat.zero_mul]; rfl

theorem int_negOfNat_add (a b : Nat) :
    Int.negOfNat (a + b) = Int.negOfNat a + Int.negOfNat b := by
  cases a with
  | zero => rw [Nat.zero_add, int_negOfNat_zero, int_zero_add]
  | succ _ =>
      cases b with
      | zero => rw [Nat.add_zero, int_negOfNat_zero, int_add_zero]
      | succ _ => rw [Nat.succ_add, Nat.add_succ]; rfl

theorem int_neg_ofNat_eq_negOfNat (n : Nat) : -(Int.ofNat n) = Int.negOfNat n := rfl

theorem int_mul_neg (x y : Int) : x * (-y) = -(x * y) := by
  cases x with
  | ofNat m =>
      cases y with
      | ofNat n =>
          cases n with
          | zero =>
              change Int.ofNat m * 0 = -(Int.ofNat m * 0)
              rw [int_mul_zero]; rfl
          | succ _ => rfl
      | negSucc n =>
          change Int.ofNat (m * (n + 1)) = -(Int.negOfNat (m * (n + 1)))
          cases m with
          | zero => rw [Nat.zero_mul]; rfl
          | succ _ => rw [Nat.succ_mul, Nat.add_succ]; rfl
  | negSucc m =>
      cases y with
      | ofNat n =>
          cases n with
          | zero =>
              change Int.negSucc m * 0 = -(Int.negSucc m * 0)
              rw [int_mul_zero]; rfl
          | succ k =>
              change Int.ofNat ((m + 1) * (k + 1)) = -(Int.negOfNat ((m + 1) * (k + 1)))
              rw [Nat.mul_succ, Nat.add_succ]; rfl
      | negSucc _ => rfl

theorem int_mul_comm (x y : Int) : x * y = y * x := by
  cases x with
  | ofNat m =>
      cases y with
      | ofNat n => exact congrArg Int.ofNat (Nat.mul_comm m n)
      | negSucc n =>
          change Int.negOfNat (m * (n + 1)) = Int.negOfNat ((n + 1) * m)
          exact congrArg Int.negOfNat (Nat.mul_comm m (n + 1))
  | negSucc m =>
      cases y with
      | ofNat n =>
          change Int.negOfNat ((m + 1) * n) = Int.negOfNat (n * (m + 1))
          exact congrArg Int.negOfNat (Nat.mul_comm (m + 1) n)
      | negSucc n =>
          exact congrArg Int.ofNat (Nat.mul_comm (m + 1) (n + 1))

theorem int_neg_mul (x y : Int) : (-x) * y = -(x * y) := by
  rw [int_mul_comm, int_mul_neg, int_mul_comm]

theorem int_mul_succ (x y : Int) : x * (y + 1) = x * y + x := by
  cases x with
  | ofNat m =>
      cases y with
      | ofNat n => exact congrArg Int.ofNat (Nat.mul_succ m n)
      | negSucc n =>
          cases n with
          | zero =>
              change Int.ofNat m * 0 = Int.negOfNat (m * 1) + Int.ofNat m
              rw [int_mul_zero, Nat.mul_one, ← int_neg_ofNat_eq_negOfNat, int_add_left_neg]
          | succ k =>
              change Int.negOfNat (m * (k + 1)) = Int.negOfNat (m * (k + 2)) + Int.ofNat m
              rw [Nat.mul_succ m (k + 1), int_negOfNat_add, int_add_assoc,
                  ← int_neg_ofNat_eq_negOfNat m, int_add_left_neg, int_add_zero]
  | negSucc m =>
      cases y with
      | ofNat n =>
          change Int.negOfNat ((m + 1) * (n + 1)) = Int.negOfNat ((m + 1) * n) + Int.negSucc m
          rw [Nat.mul_succ, int_negOfNat_add]; rfl
      | negSucc n =>
          cases n with
          | zero =>
              change Int.negSucc m * 0 = Int.ofNat ((m + 1) * 1) + Int.negSucc m
              rw [int_mul_zero, Nat.mul_one]
              change 0 = Int.ofNat (m + 1) + -(Int.ofNat (m + 1))
              rw [int_add_right_neg]
          | succ k =>
              change Int.ofNat ((m + 1) * (k + 1)) = Int.ofNat ((m + 1) * (k + 2)) + Int.negSucc m
              rw [Nat.mul_succ (m + 1) (k + 1)]
              change Int.ofNat ((m + 1) * (k + 1)) =
                (Int.ofNat ((m + 1) * (k + 1)) + Int.ofNat (m + 1)) + -(Int.ofNat (m + 1))
              rw [int_add_assoc, int_add_right_neg, int_add_zero]

theorem int_mul_pred (x y : Int) : x * (y + (-1)) = x * y + (-x) := by
  have h := int_mul_succ x (y + (-1))
  rw [int_succ_pred] at h
  have h2 := congrArg (fun z => z + (-x)) h
  rw [int_add_assoc, int_add_right_neg, int_add_zero] at h2
  exact h2.symm

theorem int_left_distrib (x y z : Int) : x * (y + z) = x * y + x * z :=
  int_ind (P := fun z => x * (y + z) = x * y + x * z)
    (by rw [int_add_zero, int_mul_zero, int_add_zero])
    (fun _ ih => by rw [int_add_succ_right, int_mul_succ, int_mul_succ, ih, int_add_assoc])
    (fun _ ih => by rw [int_add_pred_right, int_mul_pred, int_mul_pred, ih, int_add_assoc])
    z

theorem int_right_distrib (x y z : Int) : (x + y) * z = x * z + y * z := by
  rw [int_mul_comm, int_left_distrib, int_mul_comm z x, int_mul_comm z y]

theorem int_mul_assoc (x y z : Int) : (x * y) * z = x * (y * z) :=
  int_ind (P := fun z => (x * y) * z = x * (y * z))
    (by rw [int_mul_zero, int_mul_zero, int_mul_zero])
    (fun _ ih => by rw [int_mul_succ, int_mul_succ, int_left_distrib, ih])
    (fun _ ih => by rw [int_mul_pred, int_mul_pred, int_left_distrib, int_mul_neg, ih])
    z

theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← int_mul_assoc, int_mul_comm a b, int_mul_assoc]

theorem int_mul_sub (x y z : Int) : x * (y - z) = x * y - x * z := by
  rw [int_sub_def, int_left_distrib, int_mul_neg, ← int_sub_def]

theorem int_sub_mul (x y z : Int) : (x - y) * z = x * z - y * z := by
  rw [int_sub_def, int_right_distrib, int_neg_mul, ← int_sub_def]

theorem mulNonzero {x y : Int} (hx : x ≠ 0) (hy : y ≠ 0) : x * y ≠ 0 := by
  cases x with
  | ofNat a =>
    cases a with
    | zero => exact False.elim (hx rfl)
    | succ a =>
      cases y with
      | ofNat b =>
        cases b with
        | zero => exact False.elim (hy rfl)
        | succ b => intro h; cases h
      | negSucc b => intro h; cases h
  | negSucc a =>
    cases y with
    | ofNat b =>
      cases b with
      | zero => exact False.elim (hy rfl)
      | succ b => intro h; cases h
    | negSucc b => intro h; cases h

/- A row is a triple of numerators over one common positive denominator.
   Weight denominators may have either sign. The third weight is zero
   for a pair. All rational equalities below are cross products. -/
structure Row where
  x : Int
  y : Int
  z : Int

def span (w : Row) := w.x + w.y + w.z
def dot (r w : Row) := r.x * w.x + r.y * w.y + r.z * w.z
def unit (w : Row) (d : Int) := d ≠ 0 ∧ span w = d
def solves (a b w : Row) (d : Int) := unit w d ∧ dot a w = 0 ∧ dot b w = 0
def minor (a b : Row) := a.x * b.y - a.y * b.x
def gap (a : Row) := a.y - a.x
def pair (a : Row) : Row := ⟨a.y, -a.x, 0⟩

theorem pairUnit (a : Row) (h : gap a ≠ 0) : unit (pair a) (gap a) :=
  ⟨h, int_add_zero _⟩

theorem pairMoment (a b : Row) : dot b (pair a) = b.x * a.y - b.y * a.x := by
  change b.x * a.y + b.y * (-a.x) + b.z * 0 = _
  rw [int_mul_zero, int_add_zero, int_mul_neg, int_sub_def]

theorem pairLinear (a : Row) : dot a (pair a) = 0 := by
  rw [pairMoment, int_mul_comm, int_sub_self]

theorem pairQuadratic (a b : Row) : dot b (pair a) = -minor a b := by
  rw [pairMoment, int_mul_comm b.x, int_mul_comm b.y]
  unfold minor
  rw [int_sub_def, int_sub_def, int_neg_add, int_neg_neg, int_add_comm]

theorem pairObstructed (a b : Row) (h : minor a b ≠ 0) : dot b (pair a) ≠ 0 := by
  rw [pairQuadratic]
  intro e
  apply h
  rw [← int_neg_neg (minor a b), e]
  rfl

theorem pairCompatible (a b : Row) (h : minor a b = 0) : dot b (pair a) = 0 := by
  rw [pairQuadratic, h]
  rfl

theorem pairFirst (a : Row) (u v : Int) (h : a.x * u + a.y * v = 0) :
    gap a * u = a.y * (u + v) := by
  unfold gap
  rw [int_sub_mul, int_left_distrib, int_sub_def]
  have e := congrArg (fun t => t - a.x * u) h
  change a.x * u + a.y * v - a.x * u = 0 - a.x * u at e
  rw [int_add_comm, int_add_sub_cancel, int_sub_def, int_zero_add] at e
  rw [e]

theorem pairSecond (a : Row) (u v : Int) (h : a.x * u + a.y * v = 0) :
    gap a * v = -a.x * (u + v) := by
  have e := congrArg (fun t => t - a.x * u) h
  change a.x * u + a.y * v - a.x * u = 0 - a.x * u at e
  rw [int_add_comm, int_add_sub_cancel, int_sub_def, int_zero_add] at e
  unfold gap
  rw [int_sub_mul, e, int_neg_mul, int_left_distrib, int_neg_add, int_sub_def]

theorem forcedResidual (a b : Row) (u v : Int) (h : a.x * u + a.y * v = 0) :
    gap a * (b.x * u + b.y * v) = -minor a b * (u + v) := by
  rw [int_left_distrib, int_mul_left_comm _ b.x, int_mul_left_comm _ b.y,
      pairFirst a u v h, pairSecond a u v h, ← int_mul_assoc, ← int_mul_assoc,
      ← int_right_distrib, ← pairQuadratic, pairMoment, int_mul_neg, int_sub_def]

theorem noPairSolution (a b : Row) (hm : minor a b ≠ 0) (u v : Int)
    (hs : u + v ≠ 0) (hl : a.x * u + a.y * v = 0) : b.x * u + b.y * v ≠ 0 := by
  intro e
  have f := forcedResidual a b u v hl
  rw [e, int_mul_zero, ← pairQuadratic] at f
  exact mulNonzero (pairObstructed a b hm) hs f.symm

/- Cofactors of the unit row, in cyclic order. -/
def cross (a b : Row) : Row :=
  ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, minor a b⟩
def det (a b : Row) := span (cross a b)

theorem cycleCancel (p q r : Int) : p - q + (r - p) + (q - r) = 0 := by
  rw [int_add_sub_add, int_add_sub_add, int_add_comm p r, int_add_comm (r + p),
      int_add_assoc q, int_add_comm p r, int_sub_self]

theorem linear (a b : Row) : dot a (cross a b) = 0 := by
  change a.x * (a.y * b.z - a.z * b.y) + a.y * (a.z * b.x - a.x * b.z) +
    a.z * (a.x * b.y - a.y * b.x) = 0
  rw [int_mul_sub, int_mul_sub, int_mul_sub, int_mul_left_comm a.y a.x,
      int_mul_left_comm a.z a.x, int_mul_left_comm a.z a.y, cycleCancel]

theorem quadratic (a b : Row) : dot b (cross a b) = 0 := by
  change b.x * (a.y * b.z - a.z * b.y) + b.y * (a.z * b.x - a.x * b.z) +
    b.z * (a.x * b.y - a.y * b.x) = 0
  rw [int_mul_sub, int_mul_sub, int_mul_sub, int_add_comm (b.x * _ - _),
      int_mul_left_comm b.x a.y, int_mul_left_comm b.x a.z, int_mul_left_comm b.y a.z,
      int_mul_left_comm b.y a.x, int_mul_left_comm b.z a.x, int_mul_left_comm b.z a.y,
      int_mul_comm b.z b.y, int_mul_comm b.z b.x, int_mul_comm b.y b.x, cycleCancel]

theorem cramer (a b : Row) (h : det a b ≠ 0) :
    solves a b (cross a b) (det a b) :=
  ⟨⟨h, rfl⟩, linear a b, quadratic a b⟩

/-- For rows a/A and b/B, these are the actual rational denominators
    and the cross products against the target (1, 0, 0). -/
theorem rationalCramer (a b : Row) (A B : Int) (ha : A ≠ 0) (hb : B ≠ 0)
    (h : det a b ≠ 0) :
    unit (cross a b) (det a b) ∧
    (A * det a b ≠ 0 ∧ dot a (cross a b) = 0 * (A * det a b)) ∧
    (B * det a b ≠ 0 ∧ dot b (cross a b) = 0 * (B * det a b)) := by
  rw [int_zero_mul, int_zero_mul]
  exact ⟨(cramer a b h).1, ⟨mulNonzero ha h, linear a b⟩, mulNonzero hb h, quadratic a b⟩

theorem existsWeights (a b : Row) (h : det a b ≠ 0) :
    Exists (fun w => Exists (fun d => solves a b w d)) := ⟨_, _, cramer a b h⟩

theorem driftZero (a b w : Row) (d : Int) (h : solves a b w d) (s t : Int) :
    dot a w * s + dot b w * t = 0 := by
  rw [h.2.1, h.2.2, int_zero_mul, int_zero_mul, int_add_zero]

theorem rationalDrift (a b : Row) (h : det a b ≠ 0) (A B p q : Int) :
    dot a (cross a b) * (B*p*q) + dot b (cross a b) * (A*p*p) = 0 :=
  driftZero a b _ _ (cramer a b h) _ _

/- Gridiron rows in millionths and billionths. -/
def slopes : Row := ⟨11, 19, 29⟩
def thermal : Row := ⟨5, 4, 12⟩

theorem gridironLengths : (pair slopes).x = 19 ∧ (pair slopes).y = -11 ∧ gap slopes = 8 :=
  ⟨rfl, rfl, rfl⟩

theorem gridironUnit : unit (pair slopes) 8 := pairUnit slopes (by decide)

theorem gridironLinear : dot slopes (pair slopes) = 0 := pairLinear slopes

theorem gridironMinor : minor slopes thermal = -51 := rfl

theorem gridironMTE : dot thermal (pair slopes) = 51 ∧ gap slopes * 1000000000 = 8000000000 :=
  ⟨rfl, rfl⟩

theorem gridironPositive : 0 < dot thermal (pair slopes) ∧ 0 < gap slopes := by decide

def heat (t : Int) :=
  dot slopes (pair slopes) * 1000 * t + dot thermal (pair slopes) * t * t

theorem gridironParabola (t : Int) : heat t = 51 * t * t := by
  unfold heat
  rw [gridironLinear, int_zero_mul, int_zero_mul, int_zero_add, gridironMTE.1]

theorem gridironPeak :
    heat (-20) ≤ heat 40 ∧ heat (-10) ≤ heat 40 ∧ heat 0 ≤ heat 40 ∧
    heat 10 ≤ heat 40 ∧ heat 20 ≤ heat 40 ∧ heat 30 ≤ heat 40 ∧
    heat 40 * 5000000 = 51 * (gap slopes * 1000000000) := by decide

theorem gridironCofactors : (cross slopes thermal).x = 112 ∧
    (cross slopes thermal).y = 13 ∧ (cross slopes thermal).z = -51 := ⟨rfl, rfl, rfl⟩

theorem gridironRescue : solves slopes thermal (cross slopes thermal) 74 :=
  cramer slopes thermal (by decide)

theorem gridironAllTemperatures (p q : Int) :
    dot slopes (cross slopes thermal) * (1000*p*q) + dot thermal (cross slopes thermal) * (p*p) = 0 :=
  driftZero _ _ _ _ gridironRescue _ _

/- Additional signed examples. Row scales are (2,8), (12,30) and (84,198). -/
theorem positivePairExample :
    gap ⟨1,3,5⟩ = 2 ∧ dot ⟨1,4,9⟩ (pair ⟨1,3,5⟩) = -1 := ⟨rfl, rfl⟩

theorem signedPairExample :
    gap ⟨-9,28,0⟩ = 37 ∧ dot ⟨12,-5,0⟩ (pair ⟨-9,28,0⟩) = 291 := ⟨rfl, rfl⟩

theorem positiveTripleExample :
    solves ⟨1,3,5⟩ ⟨1,4,9⟩ ⟨7,-4,1⟩ 4 := cramer _ _ (by decide)

theorem signedTripleExample :
    solves ⟨-28,24,189⟩ ⟨165,-44,18⟩ ⟨8748,31689,-2728⟩ 37709 := cramer _ _ (by decide)

/- Scalar inverse curvature at λ = p/q. Compare 20q/(20p+3q)
   with q/p by positive cross multiplication. -/
def dampDen (p q : Nat) := 20*p + 3*q

theorem dampPositive (p q : Nat) (hq : 0 < q) : 0 < dampDen p q :=
  Nat.lt_of_le_of_lt (Nat.zero_le _) (Nat.lt_add_of_pos_right (Nat.mul_pos (by decide) hq))

theorem dampSmaller (p q : Nat) (hq : 0 < q) :
    20*q*p < q*dampDen p q := by
  rw [nat_mul_assoc, Nat.mul_comm 20, nat_mul_assoc, Nat.mul_comm p 20]
  exact Nat.mul_lt_mul_of_pos_left (Nat.lt_add_of_pos_right (Nat.mul_pos (by decide) hq)) hq

theorem dampBound (p q : Nat) : 20*q*3 ≤ 20*dampDen p q := by
  rw [nat_mul_assoc, Nat.mul_comm q 3]
  unfold dampDen
  rw [Nat.add_comm, Nat.left_distrib]
  exact Nat.le_add_right _ _

theorem dampStrictBound (p q : Nat) (hp : 0 < p) : 20*q*3 < 20*dampDen p q := by
  rw [nat_mul_assoc, Nat.mul_comm q 3]
  unfold dampDen
  rw [Nat.add_comm]
  exact Nat.mul_lt_mul_of_pos_left (Nat.lt_add_of_pos_right (Nat.mul_pos (by decide) hp)) (by decide)

theorem dampAtZero (q : Nat) : 20*q*3 = 20*dampDen 0 q := by
  unfold dampDen
  rw [Nat.mul_zero, Nat.zero_add, nat_mul_assoc, Nat.mul_comm q]

theorem singularNoInverse (n d : Int) (hd : d ≠ 0) : 0 * n ≠ d := by
  rw [int_zero_mul]
  exact fun e => hd e.symm

theorem inverseUnbounded (limit : Nat) :
    Exists (fun q : Nat => 0 < q ∧ limit * 1 < q ∧ 20*q*3 < 20*dampDen 1 q) := by
  refine ⟨limit + 1, Nat.zero_lt_succ _, ?_, dampStrictBound _ _ (by decide)⟩
  rw [Nat.mul_one]
  exact Nat.lt_succ_self _

def stable (p q : Nat) :=
  0 < p ∧ 0 < q ∧ 20*q*p < q*dampDen p q ∧ 20*q*3 < 20*dampDen p q

theorem allPositiveDirections (p q : Nat) (hp : 0 < p) (hq : 0 < q) : stable p q :=
  ⟨hp, hq, dampSmaller p q hq, dampStrictBound p q hp⟩

theorem smallEigenvalues : stable 1 100000 ∧ stable 1 10000 ∧ stable 1 1000 ∧
    1000 * 1 ≤ (100000 : Nat) ∧ 1000 * 1 ≤ (10000 : Nat) ∧ 1000 * 1 ≤ (1000 : Nat) := by
  unfold stable
  decide

theorem remainingDirections : stable 1 50 ∧ stable 1 10 ∧ stable 1 4 ∧ stable 1 2 ∧
    stable 1 1 ∧ stable 4 3 ∧ stable 2 1 ∧ stable 3 1 ∧ stable 7 3 ∧ stable 11 5 := by
  unfold stable
  decide

/- Channel rows with independent denominators A, B, G. -/
structure Channels where
  a : Row
  A : Int
  b : Row
  B : Int
  g : Row
  G : Int

def first : Channels := ⟨⟨1,3,5⟩, 2, ⟨4,1,9⟩, 8, ⟨1,2,4⟩, 64⟩
def second : Channels := ⟨⟨1,4,7⟩, 3, ⟨6,1,15⟩, 9, ⟨1,3,6⟩, 81⟩
def third : Channels := ⟨⟨-1,1,3⟩, 2, ⟨3,5,9⟩, 4, ⟨1,2,4⟩, 48⟩

def qNum (s : Channels) := dot s.b (pair s.a)
def qDen (s : Channels) := s.B * gap s.a
def cNum (s : Channels) := dot s.g (cross s.a s.b)
def cDen (s : Channels) := s.G * det s.a s.b

def compensated (s : Channels) :=
  0 < s.A ∧ 0 < qDen s ∧ 0 < cDen s ∧ unit (pair s.a) (gap s.a) ∧
  dot s.a (pair s.a) = 0 ∧ 0 < qNum s ∧ solves s.a s.b (cross s.a s.b) (det s.a s.b)

theorem channelLaw (s : Channels) (ha : 0 < s.A) (hq : 0 < qDen s)
    (hc : 0 < cDen s) (hg : gap s.a ≠ 0) (hr : 0 < qNum s) (hd : det s.a s.b ≠ 0) :
    compensated s :=
  ⟨ha, hq, hc, pairUnit _ hg, pairLinear _, hr, cramer _ _ hd⟩

theorem firstCompensated : compensated first := by apply channelLaw <;> decide
theorem secondCompensated : compensated second := by apply channelLaw <;> decide
theorem thirdCompensated : compensated third := by apply channelLaw <;> decide

theorem firstResidual : qNum first = 11 ∧ qDen first = 16 := ⟨rfl, rfl⟩
theorem secondResidual : qNum second = 23 ∧ qDen second = 27 := ⟨rfl, rfl⟩
theorem thirdResidual : qNum third = 8 ∧ qDen third = 8 := ⟨rfl, rfl⟩

theorem firstWeights : solves first.a first.b ⟨22,11,-11⟩ 22 :=
  cramer first.a first.b (by decide)
theorem secondWeights : solves second.a second.b ⟨53,27,-23⟩ 57 :=
  cramer second.a second.b (by decide)
theorem thirdWeights : solves third.a third.b ⟨-6,18,-8⟩ 4 :=
  cramer third.a third.b (by decide)

theorem firstCubic : cNum first = 0 ∧ cDen first = 1408 := ⟨rfl, rfl⟩
theorem secondCubic : cNum second = -4 ∧ cDen second = 4617 := ⟨rfl, rfl⟩
theorem thirdCubic : cNum third = -2 ∧ cDen third = 192 := ⟨rfl, rfl⟩

/-- At step 1/n compare |C|/n³ and |Q|/n² after clearing denominators. -/
def interior (s : Channels) (n : Nat) :=
  (cNum s).natAbs * (qDen s).natAbs < (qNum s).natAbs * (cDen s).natAbs * n

def fourSteps (s : Channels) :=
  interior s 64 ∧ interior s 32 ∧ interior s 16 ∧ interior s 8

theorem firstSteps : fourSteps first := by
  unfold fourSteps interior
  decide
theorem secondSteps : fourSteps second := by
  unfold fourSteps interior
  decide
theorem thirdSteps : fourSteps third := by
  unfold fourSteps interior
  decide

/- Rank drop. An affine line missing the origin separates the target
   from all normalized combinations, even with signed weights. -/
def affine (a : Row) (m k : Int) : Row := ⟨m*a.x+k, m*a.y+k, m*a.z+k⟩

theorem collectTerms (a b c d : Int) : a + b + (c + d) = a + c + (b + d) := by
  rw [int_add_assoc, int_add_left_comm b c, ← int_add_assoc]

theorem affineMoment (a w : Row) (m k : Int) :
    dot (affine a m k) w = m * dot a w + k * span w := by
  unfold dot affine span
  dsimp only
  rw [int_right_distrib, int_right_distrib, int_right_distrib, collectTerms (m * a.x * w.x) (k * w.x) (m * a.y * w.y),
      collectTerms (_ + _) (_ + _), int_mul_assoc, int_mul_assoc, int_mul_assoc,
      ← int_left_distrib, ← int_left_distrib, ← int_left_distrib, ← int_left_distrib]

theorem affineObstruction (a w : Row) (m k d : Int) (hk : k ≠ 0) :
    ¬ solves a (affine a m k) w d := by
  intro h
  have e := h.2.2
  rw [affineMoment, h.2.1, int_mul_zero, int_zero_add, h.1.2] at e
  exact mulNonzero hk h.1.1 e

theorem affineSingular (a : Row) (m k : Int) (hk : k ≠ 0) :
    det a (affine a m k) = 0 := by
  have h := affineMoment a (cross a (affine a m k)) m k
  rw [quadratic, linear, int_mul_zero, int_zero_add] at h
  cases decEq (det a (affine a m k)) 0 with
  | isTrue e => exact e
  | isFalse e => exact False.elim (mulNonzero hk e h.symm)

/-- Clearing all denominators in a rational line equation gives
    n β = m α + k. A nonzero intercept excludes the origin. -/
def scaled (b : Row) (n : Int) : Row := ⟨n*b.x, n*b.y, n*b.z⟩

theorem scaledMoment (b w : Row) (n : Int) : dot (scaled b n) w = n * dot b w := by
  unfold dot scaled
  dsimp only
  rw [int_mul_assoc, int_mul_assoc, int_mul_assoc, int_left_distrib, int_left_distrib]

theorem lineObstruction (a b : Row) (m n k : Int) (hk : k ≠ 0)
    (line : scaled b n = affine a m k) (w : Row) (d : Int) : ¬ solves a b w d := by
  intro h
  apply affineObstruction a w m k d hk
  refine ⟨h.1, h.2.1, ?_⟩
  rw [← line, scaledMoment, h.2.2, int_mul_zero]

theorem lineSingular (a b : Row) (m n k : Int) (hk : k ≠ 0)
    (line : scaled b n = affine a m k) : det a b = 0 := by
  cases decEq (det a b) 0 with
  | isTrue e => exact e
  | isFalse e => exact False.elim (lineObstruction a b m n k hk line _ _ (cramer a b e))

theorem constantMoment (k : Int) (w : Row) : dot ⟨k,k,k⟩ w = k * span w := by
  unfold dot span
  rw [int_left_distrib, int_left_distrib]

theorem constantObstruction (k : Int) (hk : k ≠ 0) (b w : Row) (d : Int) :
    ¬ solves ⟨k,k,k⟩ b w d := by
  intro h
  have e := h.2.1
  rw [constantMoment, h.1.2] at e
  exact mulNonzero hk h.1.1 e

theorem equalScales : det ⟨2,2,2⟩ ⟨1,3,5⟩ = 0 := rfl
theorem equalImpossible (w : Row) (d : Int) : ¬ solves ⟨2,2,2⟩ ⟨1,3,5⟩ w d :=
  constantObstruction _ (by decide) _ _ _

theorem duplicateScales : det ⟨1,1,3⟩ ⟨2,2,5⟩ = 0 :=
  lineSingular _ _ 3 2 1 (by decide) rfl

theorem duplicateImpossible (w : Row) (d : Int) : ¬ solves ⟨1,1,3⟩ ⟨2,2,5⟩ w d := by
  intro h
  have e := h.2.2
  change 2*w.x + 2*w.y + 5*w.z = 0 at e
  rw [← int_left_distrib] at e
  have l := h.2.1
  change 1*w.x + 1*w.y + 3*w.z = 0 at l
  rw [← int_left_distrib] at l
  have s := h.1.1
  rw [← h.1.2] at s
  exact noPairSolution ⟨1,3,0⟩ ⟨2,5,0⟩ (by decide) (w.x+w.y) w.z s l e

theorem proportionalSingular : det ⟨1,2,3⟩ ⟨2,4,6⟩ = 0 := rfl
theorem proportionalSolvable : solves ⟨1,2,3⟩ ⟨2,4,6⟩ ⟨2,-1,0⟩ 1 :=
  ⟨⟨by decide, rfl⟩, rfl, rfl⟩
theorem proportionalAlternative : solves ⟨1,2,3⟩ ⟨2,4,6⟩ ⟨3,0,-1⟩ 2 :=
  ⟨⟨by decide, rfl⟩, rfl, rfl⟩

/- Near-collinear rows use denominator 1000. The comparator takes
   channels 1 and 3, with weights (2,-1) in that order. -/
def nearA : Row := ⟨1000,1001,2000⟩
def nearB : Row := ⟨1000,1001,3000⟩
def nearG : Row := ⟨1,2,4⟩
def amplified : Row := ⟨1001,-1000,0⟩
def baseline : Row := ⟨2,0,-1⟩

theorem nearDet : det nearA nearB = 1000 ∧ det nearA nearB ≠ 0 := by decide

theorem nearCramer :
    (cross nearA nearB).x = amplified.x * det nearA nearB ∧
    (cross nearA nearB).y = amplified.y * det nearA nearB ∧
    (cross nearA nearB).z = amplified.z * det nearA nearB := by decide

theorem nearSolution : solves nearA nearB amplified 1 :=
  ⟨⟨by decide, rfl⟩, rfl, rfl⟩

theorem lowerNormPair : unit baseline 1 ∧ dot nearA baseline = 0 ∧
    dot nearB baseline = -1000 := ⟨⟨by decide, rfl⟩, rfl, rfl⟩

def peak (w : Row) := max w.x.natAbs (max w.y.natAbs w.z.natAbs)

theorem normAmplification : peak baseline = 2 ∧ peak amplified = 1001 ∧
    peak baseline < peak amplified ∧ 100 < peak amplified := by decide

theorem cubicAmplification : dot nearG amplified = -999 := rfl

/-- Magnitudes of the two coefficients after removing the row scales. -/
def Q := (dot nearB baseline).natAbs / 1000
def C := (dot nearG amplified).natAbs

theorem radius : Q = 1 ∧ C = 999 ∧ Q * 999 = C := by decide

/-- For |δ| = p/q both errors are expressed in units of 1/q³. -/
def errorTwo (p q : Nat) := Q * q * (p*p)
def errorThree (p : Nat) := C * p * (p*p)

theorem insideRadius (p q : Nat) (hp : 0 < p) (h : 999*p < q) :
    errorThree p < errorTwo p q := by
  unfold errorThree errorTwo
  rw [radius.1, radius.2.1, Nat.one_mul]
  exact Nat.mul_lt_mul_of_pos_right h (Nat.mul_pos hp hp)

theorem outsideRadius (p q : Nat) (hp : 0 < p) (h : q < 999*p) :
    errorTwo p q < errorThree p := by
  unfold errorThree errorTwo
  rw [radius.1, radius.2.1, Nat.one_mul]
  exact Nat.mul_lt_mul_of_pos_right h (Nat.mul_pos hp hp)

theorem atRadius (p q : Nat) (h : q = 999*p) : errorTwo p q = errorThree p := by
  unfold errorThree errorTwo
  rw [radius.1, radius.2.1, Nat.one_mul, h]

theorem halfRadius : errorThree 1 < errorTwo 1 1998 := insideRadius _ _ (by decide) (by decide)
theorem crossover : errorTwo 1 999 = errorThree 1 := atRadius _ _ rfl
theorem overshoot : errorTwo 2 999 < errorThree 2 := outsideRadius _ _ (by decide) (by decide)
theorem overshootFactor : errorThree 2 = 2 * errorTwo 2 999 := rfl

end Vandermonde
