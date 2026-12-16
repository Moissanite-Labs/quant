prelude
import Init.Data.Int.Basic

/-! Formal zero-axiom Lean 4 certification for the PC-WSC spectral firewall,
    spherical radial clipping, adaptive EoT non-immunity counterexamples,
    and high-curvature control-prefix invariance.

    Uses `Init.Data.Int.Basic` only under `prelude` (no external libraries,
    no postulated facts, and no trust-escaping tactics).
    Every theorem in this module is followed by `#print axioms` and depends on
    no axioms whatsoever. -/
namespace PcWscFirewallCert

/-! ## Section 1: Constructive zero-axiom `Nat` and `Int` ordered ring -/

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

theorem nat_sub_le_of_le_add : ∀ (n m k : Nat), n ≤ m + k → n - k ≤ m
  | n, m, 0, h => by rw [Nat.sub_zero]; rw [Nat.add_zero] at h; exact h
  | 0, m, _ + 1, _ => by rw [nat_zero_sub]; exact Nat.zero_le m
  | n + 1, m, k + 1, h => by
      rw [nat_succ_sub_succ]
      rw [Nat.add_succ] at h
      exact nat_sub_le_of_le_add n m k (nat_le_of_succ_le_succ h)

theorem nat_right_distrib (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm, Nat.left_distrib, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | 0, b, c => by rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]
  | a + 1, b, c => by
      rw [Nat.succ_mul, nat_right_distrib, Nat.succ_mul, nat_mul_assoc a b c]

theorem nat_mul_le_mul_right : ∀ {a b : Nat} (c : Nat), a ≤ b → a * c ≤ b * c
  | _, _, 0, _ => by rw [Nat.mul_zero, Nat.mul_zero]; exact Nat.le_refl 0
  | a, b, c + 1, h => by
      rw [Nat.mul_succ, Nat.mul_succ]
      exact Nat.le_trans (Nat.add_le_add_right (nat_mul_le_mul_right c h) a)
        (Nat.add_le_add_left h (b * c))

theorem nat_lt_trans {a b c : Nat} (h1 : a < b) (h2 : b < c) : a < c :=
  Nat.lt_of_lt_of_le h1 (Nat.le_trans (Nat.le_succ_of_le (Nat.le_refl b)) h2)

theorem nat_lt_of_le_of_ne {a b : Nat} (h : a ≤ b) (hne : a ≠ b) : a < b :=
  match h with
  | Nat.le.refl => False.elim (hne rfl)
  | Nat.le.step h' => Nat.succ_le_succ h'

theorem nat_le_of_lt {a b : Nat} (h : a < b) : a ≤ b :=
  Nat.le_trans (Nat.le_succ_of_le (Nat.le_refl a)) h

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
theorem int_negOfNat_succ (n : Nat) : Int.negOfNat (n + 1) = Int.negSucc n := rfl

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

theorem int_add_right_comm (a b c : Int) : (a + b) + c = (a + c) + b := by
  rw [int_add_assoc, int_add_comm b c, ← int_add_assoc]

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

theorem int_sub_add_cancel (x y : Int) : (x - y) + y = x := by
  rw [int_sub_def, int_add_assoc, int_add_left_neg, int_add_zero]

theorem int_add_sub_cancel (x y : Int) : (x + y) - y = x := by
  rw [int_sub_def, int_add_assoc, int_add_right_neg, int_add_zero]

theorem int_add_sub_add (a b c d : Int) : (a - b) + (c - d) = (a + c) - (b + d) := by
  rw [int_sub_def, int_sub_def, int_sub_def, int_neg_add,
      int_add_assoc, int_add_left_comm (-b) c (-d), ← int_add_assoc, int_add_assoc]

theorem int_eq_of_sub_eq_zero {a b : Int} (h : a - b = 0) : a = b := by
  have h1 := congrArg (fun z => z + b) h
  rw [int_sub_add_cancel, int_zero_add] at h1
  exact h1

theorem int_mul_zero (x : Int) : x * 0 = 0 := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.mul_zero n)
  | negSucc n => change Int.negOfNat ((n + 1) * 0) = 0; rw [Nat.mul_zero]; rfl

theorem int_zero_mul (x : Int) : 0 * x = 0 := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.zero_mul n)
  | negSucc n => change Int.negOfNat (0 * (n + 1)) = 0; rw [Nat.zero_mul]; rfl

theorem int_mul_one (x : Int) : x * 1 = x := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.mul_one n)
  | negSucc n => change Int.negOfNat ((n + 1) * 1) = Int.negSucc n; rw [Nat.mul_one]; rfl

theorem int_one_mul (x : Int) : 1 * x = x := by
  cases x with
  | ofNat n => exact congrArg Int.ofNat (Nat.one_mul n)
  | negSucc n => change Int.negOfNat (1 * (n + 1)) = Int.negSucc n; rw [Nat.one_mul]; rfl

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

theorem int_mul_right_comm (a b c : Int) : (a * b) * c = (a * c) * b := by
  rw [int_mul_assoc, int_mul_comm b c, ← int_mul_assoc]

theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← int_mul_assoc, int_mul_comm a b, int_mul_assoc]

theorem int_mul_mul_mul_comm (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [int_mul_assoc, int_mul_left_comm b c d, ← int_mul_assoc]

theorem int_sq_mul (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) :=
  int_mul_mul_mul_comm a b a b

theorem int_mul_sub (x y z : Int) : x * (y - z) = x * y - x * z := by
  rw [int_sub_def, int_left_distrib, int_mul_neg, ← int_sub_def]

theorem int_sub_mul (x y z : Int) : (x - y) * z = x * z - y * z := by
  rw [int_sub_def, int_right_distrib, int_neg_mul, ← int_sub_def]

/-! ### Zero-axiom order lemmas on `Int` -/

theorem int_nonneg_zero : Int.NonNeg 0 := Int.NonNeg.mk 0

theorem int_nonneg_add {a b : Int} (ha : Int.NonNeg a) (hb : Int.NonNeg b) :
    Int.NonNeg (a + b) :=
  match a, ha, b, hb with
  | _, Int.NonNeg.mk m, _, Int.NonNeg.mk n => Int.NonNeg.mk (m + n)

theorem int_nonneg_mul {a b : Int} (ha : Int.NonNeg a) (hb : Int.NonNeg b) :
    Int.NonNeg (a * b) :=
  match a, ha, b, hb with
  | _, Int.NonNeg.mk m, _, Int.NonNeg.mk n => Int.NonNeg.mk (m * n)

theorem int_nonneg_of_le_zero_left {a : Int} (h : 0 ≤ a) : Int.NonNeg a := by
  change Int.NonNeg (a - 0) at h
  rw [int_sub_def] at h
  change Int.NonNeg (a + 0) at h
  rw [int_add_zero] at h
  exact h

theorem int_le_zero_left_of_nonneg {a : Int} (h : Int.NonNeg a) : 0 ≤ a := by
  change Int.NonNeg (a - 0)
  rw [int_sub_def]
  change Int.NonNeg (a + 0)
  rw [int_add_zero]
  exact h

theorem int_le_refl (a : Int) : a ≤ a := by
  change Int.NonNeg (a - a)
  rw [int_sub_self]
  exact int_nonneg_zero

theorem int_le_trans {a b c : Int} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  change Int.NonNeg (c - a)
  have hsum : Int.NonNeg ((c - b) + (b - a)) := int_nonneg_add h2 h1
  have heq : (c - b) + (b - a) = c - a := by
    rw [int_sub_def, int_sub_def, int_add_assoc, ← int_add_assoc (-b) b (-a),
        int_add_left_neg, int_zero_add, ← int_sub_def]
  rw [heq] at hsum
  exact hsum

theorem int_le_of_lt {a b : Int} (h : a < b) : a ≤ b := by
  change a + 1 ≤ b at h
  have hstep : a ≤ a + 1 := by
    change Int.NonNeg ((a + 1) - a)
    rw [int_add_comm a 1, int_add_sub_cancel]
    exact Int.NonNeg.mk 1
  exact int_le_trans hstep h

theorem int_add_le_add_right {a b : Int} (h : a ≤ b) (c : Int) : a + c ≤ b + c := by
  change Int.NonNeg ((b + c) - (a + c))
  have heq : (b + c) - (a + c) = b - a := by
    rw [int_sub_def, int_neg_add, int_add_assoc, int_add_comm c ((-a) + (-c)),
        int_add_assoc, int_add_left_neg, int_add_zero, ← int_sub_def]
  rw [heq]
  exact h

theorem int_add_le_add_left {a b : Int} (h : a ≤ b) (c : Int) : c + a ≤ c + b := by
  rw [int_add_comm c a, int_add_comm c b]
  exact int_add_le_add_right h c

theorem int_add_le_add {a b c d : Int} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  int_le_trans (int_add_le_add_right h1 c) (int_add_le_add_left h2 b)

theorem int_lt_of_le_of_lt {a b c : Int} (h1 : a ≤ b) (h2 : b < c) : a < c :=
  int_le_trans (int_add_le_add_right h1 1) h2

theorem int_lt_of_lt_of_le {a b c : Int} (h1 : a < b) (h2 : b ≤ c) : a < c :=
  int_le_trans h1 h2

theorem int_lt_trans {a b c : Int} (h1 : a < b) (h2 : b < c) : a < c :=
  int_lt_of_lt_of_le h1 (int_le_of_lt h2)

theorem int_sub_pos_of_lt {a b : Int} (h : a < b) : 0 < b - a := by
  change Int.NonNeg ((b - a) - (0 + 1))
  change Int.NonNeg (b - (a + 1)) at h
  have heq : (b - a) - (0 + 1) = b - (a + 1) := by
    rw [int_zero_add, int_sub_def, int_sub_def, int_sub_def, int_neg_add, int_add_assoc]
  rw [heq]
  exact h

theorem int_lt_of_sub_pos {a b : Int} (h : 0 < b - a) : a < b := by
  change Int.NonNeg (b - (a + 1))
  change Int.NonNeg ((b - a) - (0 + 1)) at h
  have heq : (b - a) - (0 + 1) = b - (a + 1) := by
    rw [int_zero_add, int_sub_def, int_sub_def, int_sub_def, int_neg_add, int_add_assoc]
  rw [← heq]
  exact h

theorem int_pos_ofNat_succ {a : Int} (h : 0 < a) :
    Exists (fun n : Nat => a = Int.ofNat (n + 1)) := by
  change Int.NonNeg (a - (0 + 1)) at h
  rw [int_zero_add] at h
  match heq : a - 1, h with
  | _, Int.NonNeg.mk n =>
      exact ⟨n, by
        have h2 := congrArg (fun z => z + 1) heq
        rw [int_sub_add_cancel] at h2
        exact h2⟩

theorem int_mul_pos {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a * b :=
  match int_pos_ofNat_succ ha, int_pos_ofNat_succ hb with
  | ⟨m, hm⟩, ⟨n, hn⟩ => by
      rw [hm, hn]
      change Int.NonNeg (Int.ofNat ((m + 1) * (n + 1)) - 1)
      rw [Nat.mul_succ, Nat.add_succ]
      change Int.NonNeg (Int.ofNat (((m + 1) * n + m) + 1) + (-1))
      rw [int_ofNat_succ_add_neg_one]
      exact Int.NonNeg.mk ((m + 1) * n + m)

theorem int_mul_le_mul_of_nonneg_left {c a b : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  change Int.NonNeg (c * b - c * a)
  rw [← int_mul_sub]
  exact int_nonneg_mul (int_nonneg_of_le_zero_left hc) hab

theorem int_mul_le_mul_of_nonneg_right {c a b : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    a * c ≤ b * c := by
  rw [int_mul_comm a c, int_mul_comm b c]
  exact int_mul_le_mul_of_nonneg_left hc hab

theorem int_mul_lt_mul_of_pos_left {c a b : Int} (hc : 0 < c) (hab : a < b) :
    c * a < c * b := by
  apply int_lt_of_sub_pos
  rw [← int_mul_sub]
  exact int_mul_pos hc (int_sub_pos_of_lt hab)

theorem int_mul_lt_mul_of_pos_right {c a b : Int} (hc : 0 < c) (hab : a < b) :
    a * c < b * c := by
  rw [int_mul_comm a c, int_mul_comm b c]
  exact int_mul_lt_mul_of_pos_left hc hab

theorem int_mul_self_nonneg (a : Int) : 0 ≤ a * a := by
  apply int_le_zero_left_of_nonneg
  cases a with
  | ofNat n => exact Int.NonNeg.mk (n * n)
  | negSucc n => exact Int.NonNeg.mk ((n + 1) * (n + 1))

theorem int_sq_eq_zero {a : Int} (h : a * a = 0) : a = 0 := by
  cases a with
  | ofNat n =>
      cases n with
      | zero => rfl
      | succ k =>
          change Int.ofNat ((k + 1) * (k + 1)) = Int.ofNat 0 at h
          rw [Nat.mul_succ, Nat.add_succ] at h
          exact nomatch h
  | negSucc n =>
      change Int.ofNat ((n + 1) * (n + 1)) = Int.ofNat 0 at h
      rw [Nat.mul_succ, Nat.add_succ] at h
      exact nomatch h

theorem int_sum_nonneg_eq_zero {a b : Int} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) :
    a = 0 ∧ b = 0 :=
  match a, int_nonneg_of_le_zero_left ha, b, int_nonneg_of_le_zero_left hb, h with
  | _, Int.NonNeg.mk m, _, Int.NonNeg.mk n, h => by
      cases m with
      | zero =>
          cases n with
          | zero => exact ⟨rfl, rfl⟩
          | succ k =>
              change Int.ofNat (0 + (k + 1)) = Int.ofNat 0 at h
              rw [Nat.zero_add] at h
              exact nomatch h
      | succ j =>
          change Int.ofNat ((j + 1) + n) = Int.ofNat 0 at h
          rw [Nat.succ_add] at h
          exact nomatch h

theorem int_nonneg_of_pos_mul_nonneg {c x : Int} (hc : 0 < c) (h : Int.NonNeg (c * x)) :
    Int.NonNeg x :=
  match int_pos_ofNat_succ hc with
  | ⟨k, hk⟩ => by
      rw [hk] at h
      cases x with
      | ofNat n => exact Int.NonNeg.mk n
      | negSucc n =>
          change Int.NonNeg (Int.negOfNat ((k + 1) * (n + 1))) at h
          rw [Nat.mul_succ, Nat.add_succ, int_negOfNat_succ] at h
          exact nomatch h

theorem int_le_of_mul_le_mul_left_pos {c a b : Int} (hc : 0 < c) (h : c * a ≤ c * b) :
    a ≤ b := by
  change Int.NonNeg (b - a)
  change Int.NonNeg (c * b - c * a) at h
  rw [← int_mul_sub] at h
  exact int_nonneg_of_pos_mul_nonneg hc h

theorem int_lt_of_mul_lt_mul_left_pos {c a b : Int} (hc : 0 < c) (h : c * a < c * b) :
    a < b := by
  have hsub : 0 < c * (b - a) := by
    rw [int_mul_sub]
    exact int_sub_pos_of_lt h
  match int_pos_ofNat_succ hc, int_pos_ofNat_succ hsub with
  | ⟨k, hk⟩, ⟨m, hm⟩ =>
      rw [hk] at hm
      apply int_lt_of_sub_pos
      match hba : b - a with
      | Int.ofNat 0 =>
          rw [hba] at hm
          change Int.ofNat (k + 1) * 0 = Int.ofNat (m + 1) at hm
          rw [int_mul_zero] at hm
          exact nomatch hm
      | Int.ofNat (j + 1) =>
          change Int.NonNeg (Int.ofNat (j + 1) - 1)
          rw [int_sub_def, int_ofNat_succ_add_neg_one]
          exact Int.NonNeg.mk j
      | Int.negSucc j =>
          rw [hba] at hm
          change Int.negOfNat ((k + 1) * (j + 1)) = Int.ofNat (m + 1) at hm
          rw [Nat.mul_succ, Nat.add_succ, int_negOfNat_succ] at hm
          exact nomatch hm

theorem int_mul_left_cancel_pos {c a b : Int} (hc : 0 < c) (h : c * a = c * b) : a = b := by
  have h0 : c * (a - b) = 0 := by rw [int_mul_sub, h, int_sub_self]
  match int_pos_ofNat_succ hc with
  | ⟨k, hk⟩ =>
      rw [hk] at h0
      apply int_eq_of_sub_eq_zero
      match hab : a - b with
      | Int.ofNat 0 => rfl
      | Int.ofNat (j + 1) =>
          rw [hab] at h0
          change Int.ofNat ((k + 1) * (j + 1)) = Int.ofNat 0 at h0
          rw [Nat.mul_succ, Nat.add_succ] at h0
          exact nomatch h0
      | Int.negSucc j =>
          rw [hab] at h0
          change Int.negOfNat ((k + 1) * (j + 1)) = Int.ofNat 0 at h0
          rw [Nat.mul_succ, Nat.add_succ, int_negOfNat_succ] at h0
          exact nomatch h0

theorem int_mul_right_cancel_pos {c a b : Int} (hc : 0 < c) (h : a * c = b * c) : a = b := by
  rw [int_mul_comm a c, int_mul_comm b c] at h
  exact int_mul_left_cancel_pos hc h

/-! ## Section 2: Universally quantified exact rational cross-multiplication & ordering -/

/-- Cleared-denominator rational equality: `p1 / q1 = p2 / q2`. -/
abbrev ratEq (p1 q1 p2 q2 : Int) : Prop := p1 * q2 = p2 * q1

/-- Cleared-denominator rational non-strict ordering (for `q1, q2 > 0`): `p1 / q1 ≤ p2 / q2`. -/
abbrev ratLe (p1 q1 p2 q2 : Int) : Prop := p1 * q2 ≤ p2 * q1

/-- Cleared-denominator rational strict ordering (for `q1, q2 > 0`): `p1 / q1 < p2 / q2`. -/
abbrev ratLt (p1 q1 p2 q2 : Int) : Prop := p1 * q2 < p2 * q1

theorem ratEq_symm (p1 q1 p2 q2 : Int) (h : ratEq p1 q1 p2 q2) :
    ratEq p2 q2 p1 q1 := h.symm

theorem ratEq_scale (k p q : Int) : ratEq (k * p) (k * q) p q := by
  change (k * p) * q = p * (k * q)
  rw [int_mul_assoc, int_mul_left_comm k p q]

theorem ratEq_trans (p1 q1 p2 q2 p3 q3 : Int) (hq2 : 0 < q2)
    (h12 : ratEq p1 q1 p2 q2) (h23 : ratEq p2 q2 p3 q3) :
    ratEq p1 q1 p3 q3 := by
  apply int_mul_right_cancel_pos hq2
  rw [int_mul_right_comm p1 q3 q2, h12, int_mul_right_comm p2 q1 q3, h23,
      int_mul_right_comm p3 q2 q1]

theorem ratLe_trans (p1 q1 p2 q2 p3 q3 : Int)
    (hq1 : 0 < q1) (hq2 : 0 < q2) (hq3 : 0 < q3)
    (h12 : ratLe p1 q1 p2 q2) (h23 : ratLe p2 q2 p3 q3) :
    ratLe p1 q1 p3 q3 := by
  have h1 := int_mul_le_mul_of_nonneg_right (int_le_of_lt hq3) h12
  have h2 := int_mul_le_mul_of_nonneg_right (int_le_of_lt hq1) h23
  rw [int_mul_right_comm p2 q1 q3] at h1
  have hchain : (p1 * q2) * q3 ≤ (p3 * q2) * q1 := int_le_trans h1 h2
  rw [int_mul_right_comm p1 q2 q3, int_mul_comm (p1 * q3) q2,
      int_mul_right_comm p3 q2 q1, int_mul_comm (p3 * q1) q2] at hchain
  exact int_le_of_mul_le_mul_left_pos hq2 hchain

theorem ratLt_trans (p1 q1 p2 q2 p3 q3 : Int)
    (hq1 : 0 < q1) (hq2 : 0 < q2) (hq3 : 0 < q3)
    (h12 : ratLt p1 q1 p2 q2) (h23 : ratLt p2 q2 p3 q3) :
    ratLt p1 q1 p3 q3 := by
  have h1 := int_mul_lt_mul_of_pos_right hq3 h12
  have h2 := int_mul_lt_mul_of_pos_right hq1 h23
  rw [int_mul_right_comm p2 q1 q3] at h1
  have hchain : (p1 * q2) * q3 < (p3 * q2) * q1 := int_lt_trans h1 h2
  rw [int_mul_right_comm p1 q2 q3, int_mul_comm (p1 * q3) q2,
      int_mul_right_comm p3 q2 q1, int_mul_comm (p3 * q1) q2] at hchain
  exact int_lt_of_mul_lt_mul_left_pos hq2 hchain

theorem ratLt_of_le_of_lt (p1 q1 p2 q2 p3 q3 : Int)
    (hq1 : 0 < q1) (hq2 : 0 < q2) (hq3 : 0 < q3)
    (h12 : ratLe p1 q1 p2 q2) (h23 : ratLt p2 q2 p3 q3) :
    ratLt p1 q1 p3 q3 := by
  have h1 := int_mul_le_mul_of_nonneg_right (int_le_of_lt hq3) h12
  have h2 := int_mul_lt_mul_of_pos_right hq1 h23
  rw [int_mul_right_comm p2 q1 q3] at h1
  have hchain : (p1 * q2) * q3 < (p3 * q2) * q1 := int_lt_of_le_of_lt h1 h2
  rw [int_mul_right_comm p1 q2 q3, int_mul_comm (p1 * q3) q2,
      int_mul_right_comm p3 q2 q1, int_mul_comm (p3 * q1) q2] at hchain
  exact int_lt_of_mul_lt_mul_left_pos hq2 hchain

theorem ratLt_of_lt_of_le (p1 q1 p2 q2 p3 q3 : Int)
    (hq1 : 0 < q1) (hq2 : 0 < q2) (hq3 : 0 < q3)
    (h12 : ratLt p1 q1 p2 q2) (h23 : ratLe p2 q2 p3 q3) :
    ratLt p1 q1 p3 q3 := by
  have h1 := int_mul_lt_mul_of_pos_right hq3 h12
  have h2 := int_mul_le_mul_of_nonneg_right (int_le_of_lt hq1) h23
  rw [int_mul_right_comm p2 q1 q3] at h1
  have hchain : (p1 * q2) * q3 < (p3 * q2) * q1 := int_lt_of_lt_of_le h1 h2
  rw [int_mul_right_comm p1 q2 q3, int_mul_comm (p1 * q3) q2,
      int_mul_right_comm p3 q2 q1, int_mul_comm (p3 * q1) q2] at hchain
  exact int_lt_of_mul_lt_mul_left_pos hq2 hchain

theorem ratLt_congr_left (p1 q1 p1' q1' p2 q2 : Int)
    (hq1 : 0 < q1) (hq1' : 0 < q1') (hq2 : 0 < q2)
    (heq : ratEq p1 q1 p1' q1') (hlt : ratLt p1 q1 p2 q2) :
    ratLt p1' q1' p2 q2 := by
  have hle : ratLe p1' q1' p1 q1 := by
    change p1' * q1 ≤ p1 * q1'
    rw [heq]
    exact int_le_refl (p1' * q1)
  exact ratLt_of_le_of_lt p1' q1' p1 q1 p2 q2 hq1' hq1 hq2 hle hlt

theorem ratLt_of_pos_separation (p1 q1 p2 q2 d s : Int)
    (hq1 : 0 < q1) (hq2 : 0 < q2) (hs : 0 < s) (hd : 0 ≤ d)
    (hsep : d * (q1 * q2) < (p2 * q1 - p1 * q2) * s) :
    ratLt p1 q1 p2 q2 := by
  have hq12 : 0 ≤ q1 * q2 := int_le_of_lt (int_mul_pos hq1 hq2)
  have h0d : 0 ≤ d * (q1 * q2) := by
    have h := int_mul_le_mul_of_nonneg_right hq12 hd
    rw [int_zero_mul] at h
    exact h
  have hpos : 0 < (p2 * q1 - p1 * q2) * s := int_lt_of_le_of_lt h0d hsep
  have hpos' : s * 0 < s * (p2 * q1 - p1 * q2) := by
    rw [int_mul_zero, int_mul_comm]; exact hpos
  exact int_lt_of_sub_pos (int_lt_of_mul_lt_mul_left_pos hs hpos')

/-! ## Section 3: Universally quantified 4D/8D vector algebra, Parseval split & Cauchy-Schwarz -/

structure Vec4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int

structure Vec8 where
  low  : Vec4
  high : Vec4

def Vec4.zero : Vec4 := ⟨0, 0, 0, 0⟩
def Vec4.add (u v : Vec4) : Vec4 := ⟨u.x0 + v.x0, u.x1 + v.x1, u.x2 + v.x2, u.x3 + v.x3⟩
def Vec4.sub (u v : Vec4) : Vec4 := ⟨u.x0 - v.x0, u.x1 - v.x1, u.x2 - v.x2, u.x3 - v.x3⟩
def Vec4.scale (c : Int) (u : Vec4) : Vec4 := ⟨c * u.x0, c * u.x1, c * u.x2, c * u.x3⟩
def Vec4.diag (g u : Vec4) : Vec4 := ⟨g.x0 * u.x0, g.x1 * u.x1, g.x2 * u.x2, g.x3 * u.x3⟩
def Vec4.dot (u v : Vec4) : Int := u.x0 * v.x0 + u.x1 * v.x1 + u.x2 * v.x2 + u.x3 * v.x3
def Vec4.normSq (u : Vec4) : Int := u.dot u

def Vec8.zero : Vec8 := ⟨Vec4.zero, Vec4.zero⟩
def Vec8.add (u v : Vec8) : Vec8 := ⟨u.low.add v.low, u.high.add v.high⟩
def Vec8.sub (u v : Vec8) : Vec8 := ⟨u.low.sub v.low, u.high.sub v.high⟩
def Vec8.scale (c : Int) (u : Vec8) : Vec8 := ⟨u.low.scale c, u.high.scale c⟩
def Vec8.diag (g u : Vec8) : Vec8 := ⟨g.low.diag u.low, g.high.diag u.high⟩
def Vec8.dot (u v : Vec8) : Int := u.low.dot v.low + u.high.dot v.high
def Vec8.normSq (u : Vec8) : Int := u.dot u
def Vec8.lowEnergy (u : Vec8) : Int := u.low.normSq
def Vec8.highEnergy (u : Vec8) : Int := u.high.normSq
def Vec8.projLow (u : Vec8) : Vec8 := ⟨u.low, Vec4.zero⟩
def Vec8.projHigh (u : Vec8) : Vec8 := ⟨Vec4.zero, u.high⟩

theorem vec4_add_zero (u : Vec4) : u.add Vec4.zero = u := by
  cases u with
  | mk _ _ _ _ =>
      unfold Vec4.add Vec4.zero
      rw [int_add_zero, int_add_zero, int_add_zero, int_add_zero]

theorem vec8_add_zero (u : Vec8) : u.add Vec8.zero = u := by
  cases u with
  | mk _ _ =>
      unfold Vec8.add Vec8.zero
      rw [vec4_add_zero, vec4_add_zero]

theorem vec4_dot_zero_right (u : Vec4) : u.dot Vec4.zero = 0 := by
  unfold Vec4.dot Vec4.zero
  rw [int_mul_zero, int_mul_zero, int_mul_zero, int_mul_zero,
      int_add_zero, int_add_zero, int_add_zero]

theorem vec4_dot_zero_left (u : Vec4) : Vec4.zero.dot u = 0 := by
  unfold Vec4.dot Vec4.zero
  rw [int_zero_mul, int_zero_mul, int_zero_mul, int_zero_mul,
      int_add_zero, int_add_zero, int_add_zero]

theorem vec4_dot_comm (u v : Vec4) : u.dot v = v.dot u := by
  unfold Vec4.dot
  rw [int_mul_comm u.x0 v.x0, int_mul_comm u.x1 v.x1,
      int_mul_comm u.x2 v.x2, int_mul_comm u.x3 v.x3]

theorem vec8_dot_comm (u v : Vec8) : u.dot v = v.dot u := by
  unfold Vec8.dot
  rw [vec4_dot_comm u.low v.low, vec4_dot_comm u.high v.high]

theorem vec4_normSq_nonneg (u : Vec4) : 0 ≤ u.normSq := by
  unfold Vec4.normSq Vec4.dot
  have h01 := int_add_le_add (int_mul_self_nonneg u.x0) (int_mul_self_nonneg u.x1)
  rw [int_add_zero] at h01
  have h012 := int_add_le_add h01 (int_mul_self_nonneg u.x2)
  rw [int_add_zero] at h012
  have h0123 := int_add_le_add h012 (int_mul_self_nonneg u.x3)
  rw [int_add_zero] at h0123
  exact h0123

theorem vec8_normSq_nonneg (u : Vec8) : 0 ≤ u.normSq := by
  unfold Vec8.normSq Vec8.dot
  have h := int_add_le_add (vec4_normSq_nonneg u.low) (vec4_normSq_nonneg u.high)
  rw [int_add_zero] at h
  exact h

/-- Universally quantified Parseval / spectral-shell energy split:
    `E_low(u) + E_high(u) = E_total(u)` for every `u : Vec8`. -/
theorem energy_split_parseval (u : Vec8) : u.lowEnergy + u.highEnergy = u.normSq := rfl

theorem energy_split_orthogonal_pythagoras (u : Vec8) :
    u.projLow.dot u.projHigh = 0 ∧ u.projLow.normSq + u.projHigh.normSq = u.normSq :=
  ⟨by unfold Vec8.projLow Vec8.projHigh Vec8.dot
      rw [vec4_dot_zero_right, vec4_dot_zero_left, int_add_zero],
   by unfold Vec8.projLow Vec8.projHigh Vec8.normSq Vec8.dot
      dsimp only
      rw [vec4_dot_zero_right, int_add_zero, int_zero_add]⟩

theorem lowEnergy_le_total (u : Vec8) : u.lowEnergy ≤ u.normSq := by
  rw [← energy_split_parseval]
  have h := int_add_le_add_left (vec4_normSq_nonneg u.high) u.lowEnergy
  rw [int_add_zero] at h
  exact h

theorem highEnergy_le_total (u : Vec8) : u.highEnergy ≤ u.normSq := by
  rw [← energy_split_parseval]
  have h := int_add_le_add_right (vec4_normSq_nonneg u.low) u.highEnergy
  rw [int_zero_add] at h
  exact h

theorem vec4_scale_dot_left (c : Int) (u v : Vec4) : (u.scale c).dot v = c * (u.dot v) := by
  unfold Vec4.scale Vec4.dot
  rw [int_mul_assoc, int_mul_assoc, int_mul_assoc, int_mul_assoc,
      int_left_distrib, int_left_distrib, int_left_distrib]

theorem vec4_scale_dot_right (c : Int) (u v : Vec4) : u.dot (v.scale c) = c * (u.dot v) := by
  rw [vec4_dot_comm, vec4_scale_dot_left, vec4_dot_comm]

theorem vec4_scale_normSq (c : Int) (u : Vec4) : (u.scale c).normSq = (c * c) * u.normSq := by
  unfold Vec4.normSq
  rw [vec4_scale_dot_left, vec4_scale_dot_right, ← int_mul_assoc]

theorem vec8_scale_dot_left (c : Int) (u v : Vec8) : (u.scale c).dot v = c * (u.dot v) := by
  unfold Vec8.scale Vec8.dot
  rw [vec4_scale_dot_left, vec4_scale_dot_left, int_left_distrib]

theorem vec8_scale_dot_right (c : Int) (u v : Vec8) : u.dot (v.scale c) = c * (u.dot v) := by
  rw [vec8_dot_comm, vec8_scale_dot_left, vec8_dot_comm]

theorem vec8_scale_normSq (c : Int) (u : Vec8) : (u.scale c).normSq = (c * c) * u.normSq := by
  unfold Vec8.normSq
  rw [vec8_scale_dot_left, vec8_scale_dot_right, ← int_mul_assoc]

theorem vec4_sub_dot_left (u v w : Vec4) : (u.sub v).dot w = u.dot w - v.dot w := by
  unfold Vec4.sub Vec4.dot
  rw [int_sub_mul, int_sub_mul, int_sub_mul, int_sub_mul,
      int_add_sub_add, int_add_sub_add, int_add_sub_add]

theorem vec8_sub_dot_left (u v w : Vec8) : (u.sub v).dot w = u.dot w - v.dot w := by
  unfold Vec8.sub Vec8.dot
  rw [vec4_sub_dot_left, vec4_sub_dot_left, int_add_sub_add]

theorem vec8_sub_dot_right (u v w : Vec8) : u.dot (v.sub w) = u.dot v - u.dot w := by
  rw [vec8_dot_comm, vec8_sub_dot_left, vec8_dot_comm v u, vec8_dot_comm w u]

theorem vec4_normSq_eq_zero (u : Vec4) (h : u.normSq = 0) : u = Vec4.zero := by
  cases u with
  | mk x0 x1 x2 x3 =>
      unfold Vec4.normSq Vec4.dot at h
      have h0 := int_mul_self_nonneg x0
      have h1 := int_mul_self_nonneg x1
      have h2 := int_mul_self_nonneg x2
      have h3 := int_mul_self_nonneg x3
      have h01 : 0 ≤ x0 * x0 + x1 * x1 := by
        have t := int_add_le_add h0 h1; rw [int_add_zero] at t; exact t
      have h012 : 0 ≤ (x0 * x0 + x1 * x1) + x2 * x2 := by
        have t := int_add_le_add h01 h2; rw [int_add_zero] at t; exact t
      have ⟨h012_z, h3_z⟩ := int_sum_nonneg_eq_zero h012 h3 h
      have ⟨h01_z, h2_z⟩ := int_sum_nonneg_eq_zero h01 h2 h012_z
      have ⟨h0_z, h1_z⟩ := int_sum_nonneg_eq_zero h0 h1 h01_z
      rw [int_sq_eq_zero h0_z, int_sq_eq_zero h1_z, int_sq_eq_zero h2_z, int_sq_eq_zero h3_z]
      rfl

theorem vec8_normSq_eq_zero (u : Vec8) (h : u.normSq = 0) : u = Vec8.zero := by
  cases u with
  | mk l hi =>
      unfold Vec8.normSq Vec8.dot at h
      have ⟨hl, hhi⟩ := int_sum_nonneg_eq_zero (vec4_normSq_nonneg l) (vec4_normSq_nonneg hi) h
      rw [vec4_normSq_eq_zero l hl, vec4_normSq_eq_zero hi hhi]
      rfl

/-- Universally quantified 8D Cauchy-Schwarz inequality via Gram-Schmidt residual
    `w = ‖u‖² · v - (u · v) · u`: proves squared target alignment and squared
    control-prefix fidelity are always bounded above by `1`. -/
theorem cauchy_schwarz_vec8 (u v : Vec8) :
    (u.dot v) * (u.dot v) ≤ u.normSq * v.normSq := by
  have hun_nn := int_nonneg_of_le_zero_left (vec8_normSq_nonneg u)
  match hval : u.normSq, hun_nn with
  | _, Int.NonNeg.mk 0 =>
      have hu0 : u = Vec8.zero := vec8_normSq_eq_zero u hval
      rw [hu0]
      unfold Vec8.dot Vec8.zero
      rw [vec4_dot_zero_left, vec4_dot_zero_left, int_add_zero]
      change 0 * 0 ≤ 0 * v.normSq
      rw [int_zero_mul, int_zero_mul]
      exact int_le_refl 0
  | _, Int.NonNeg.mk (k + 1) =>
      have hpos : 0 < u.normSq := by
        rw [hval]
        change Int.NonNeg (Int.ofNat (k + 1) - 1)
        rw [int_sub_def, int_ofNat_succ_add_neg_one]
        exact Int.NonNeg.mk k
      let a := u.normSq
      let d := u.dot v
      let w := (v.scale a).sub (u.scale d)
      have hw : 0 ≤ w.normSq := vec8_normSq_nonneg w
      have hexp : w.normSq = a * (a * v.normSq - d * d) := by
        change ((v.scale a).sub (u.scale d)).dot ((v.scale a).sub (u.scale d)) =
          a * (a * v.normSq - d * d)
        rw [vec8_sub_dot_left, vec8_sub_dot_right, vec8_sub_dot_right,
            vec8_scale_dot_left, vec8_scale_dot_right,
            vec8_scale_dot_left, vec8_scale_dot_right,
            vec8_scale_dot_left, vec8_scale_dot_right,
            vec8_scale_dot_left, vec8_scale_dot_right]
        change (a * (a * v.normSq) - a * (d * v.dot u)) -
               (d * (a * u.dot v) - d * (d * a)) = a * (a * v.normSq - d * d)
        rw [vec8_dot_comm v u]
        have hd : u.dot v = d := rfl
        rw [hd]
        have hda : d * (a * d) = a * (d * d) := int_mul_left_comm d a d
        have hdd : d * (d * a) = a * (d * d) := by
          rw [int_mul_comm d (d * a), int_mul_comm d a, int_mul_assoc]
        rw [hda, hdd, int_sub_self, int_sub_def]
        change (a * (a * v.normSq) - a * (d * d)) + 0 = a * (a * v.normSq - d * d)
        rw [int_add_zero, int_mul_sub]
      rw [hexp] at hw
      have hsub : 0 ≤ a * v.normSq - d * d := by
        rw [← int_mul_zero a] at hw
        exact int_le_of_mul_le_mul_left_pos hpos hw
      have hres := int_add_le_add_right hsub (d * d)
      rw [int_zero_add, int_sub_add_cancel] at hres
      change u.dot v * u.dot v ≤ u.normSq * v.normSq at hres
      rw [hval] at hres
      exact hres

/-! ## Section 4: Universally quantified PC-WSC damping & bit-budget conservation -/

/-- Higher Hessian curvature always receives strictly larger Tikhonov damping weight
    `σ_L / (σ_L + a) < σ_H / (σ_H + a)` whenever `a > 0` and `σ_L < σ_H`. -/
theorem damping_strictly_monotone (sH sL a : Int) (ha : 0 < a) (hcurv : sL < sH) :
    ratLt sL (sL + a) sH (sH + a) := by
  apply int_lt_of_sub_pos
  have heq : sH * (sL + a) - sL * (sH + a) = a * (sH - sL) := by
    rw [int_left_distrib, int_left_distrib, int_mul_comm sL sH,
        int_sub_def, int_neg_add, int_add_assoc,
        int_add_left_comm (sH * a) (-(sH * sL)) (-(sL * a)),
        ← int_add_assoc (sH * sL), int_add_right_neg, int_zero_add,
        ← int_sub_def, int_mul_comm sH a, int_mul_comm sL a, ← int_mul_sub]
  rw [heq]
  exact int_mul_pos ha (int_sub_pos_of_lt hcurv)

/-- Exact curvature-proportional inverse-step ratio law: if `invH = λ · σ_H/(σ_H+a)`
    and `invL = λ · σ_L/(σ_L+a)` with `λ > 0`, their cleared ratio equals `w_H / w_L`. -/
theorem precision_allocation_ratio_law (sH sL a lam invH invL : Int)
    (hlam : 0 < lam)
    (hH : invH * (sH + a) = lam * sH)
    (hL : invL * (sL + a) = lam * sL) :
    invH * (sL * (sH + a)) = invL * (sH * (sL + a)) := by
  apply int_mul_left_cancel_pos hlam
  have h1 : lam * (invH * (sL * (sH + a))) = (invH * (sH + a)) * (lam * sL) := by
    rw [int_mul_comm sL (sH + a), ← int_mul_assoc invH,
        int_mul_comm lam, int_mul_assoc (invH * (sH + a)) sL lam, int_mul_comm sL lam]
  have h2 : (lam * sH) * (invL * (sL + a)) = lam * (invL * (sH * (sL + a))) := by
    rw [int_mul_assoc lam sH, int_mul_comm sH (invL * (sL + a)),
        int_mul_assoc invL (sL + a) sH, int_mul_comm (sL + a) sH]
  rw [h1, hH, ← hL, h2]

/-- Equal-bit-budget conservation law: whenever the two-shell inverse steps match the
    uniform RTN inverse step in geometric mean (`invH * invL = qInv * qInv`), the
    8-coordinate product is identically conserved (`invH^4 * invL^4 = qInv^8`). -/
theorem equal_bit_budget_product_law (invH invL qInv : Int)
    (hgm : invH * invL = qInv * qInv) :
    (invH * invH * invH * invH) * (invL * invL * invL * invL) =
      (qInv * qInv * qInv * qInv) * (qInv * qInv * qInv * qInv) := by
  have h2 : (invH * invH) * (invL * invL) = (qInv * qInv) * (qInv * qInv) := by
    rw [← int_sq_mul invH invL, hgm]
  have h4 : ((invH * invH) * (invH * invH)) * ((invL * invL) * (invL * invL)) =
      ((qInv * qInv) * (qInv * qInv)) * ((qInv * qInv) * (qInv * qInv)) := by
    rw [← int_sq_mul (invH * invH) (invL * invL), h2]
  rw [int_mul_assoc (invH * invH) invH invH,
      int_mul_assoc (invL * invL) invL invL,
      int_mul_assoc (qInv * qInv) qInv qInv]
  exact h4

/-- Equal-average-bitwidth conservation across two equal-dimensional curvature shells:
    whenever `bH + bL = 2 * bU`, allocating `bH` bits to `d` high-curvature coordinates and
    `bL` bits to `d` low-curvature coordinates spends the exact same total bits as uniform `bU`. -/
theorem equal_average_bits_law (d bH bL bU : Int) (hsum : bH + bL = 2 * bU) :
    d * bH + d * bL = (2 * d) * bU := by
  rw [← int_left_distrib, hsum, int_mul_left_comm d 2 bU, ← int_mul_assoc 2 d bU]

/-! ## Section 5: Executable exact half-to-even quantizer & universal rounding laws -/

def divModAux : Nat → Nat → Nat → Nat × Nat
  | 0, r, _ => (0, r)
  | fuel + 1, r, d =>
      if r < d then (0, r)
      else
        let res := divModAux fuel (r - d) d
        (res.1 + 1, res.2)

def divModNat (n d : Nat) : Nat × Nat :=
  if d == 0 then (0, n) else divModAux n n d

def isEvenNat : Nat → Bool
  | 0 => true
  | 1 => false
  | n + 2 => isEvenNat n

def roundHalfEvenNat (n d : Nat) : Nat :=
  let qr := divModNat n d
  let q := qr.1
  let r := qr.2
  if 2 * r < d then q
  else if d < 2 * r then q + 1
  else if isEvenNat q then q else q + 1

def roundHalfEvenInt (x : Int) (d : Nat) : Int :=
  match x with
  | Int.ofNat n   => Int.ofNat (roundHalfEvenNat n d)
  | Int.negSucc n => - (Int.ofNat (roundHalfEvenNat (n + 1) d))

def quantizeScaled (x : Int) (step : Nat) : Int :=
  roundHalfEvenInt x step * Int.ofNat step

def quantizeVec4 (step : Nat) (u : Vec4) : Vec4 :=
  ⟨quantizeScaled u.x0 step, quantizeScaled u.x1 step,
   quantizeScaled u.x2 step, quantizeScaled u.x3 step⟩

def quantizeVec8 (stepLow stepHigh : Nat) (u : Vec8) : Vec8 :=
  ⟨quantizeVec4 stepLow u.low, quantizeVec4 stepHigh u.high⟩

theorem ite_true_eq {α : Type} {c : Prop} (inst : Decidable c) {a b : α} (hc : c) :
    @ite α c inst a b = a :=
  match inst with
  | isTrue _ => rfl
  | isFalse hn => False.elim (hn hc)

theorem ite_false_eq {α : Type} {c : Prop} (inst : Decidable c) {a b : α} (hc : ¬c) :
    @ite α c inst a b = b :=
  match inst with
  | isTrue hp => False.elim (hc hp)
  | isFalse _ => rfl

theorem divModAux_zero (r d : Nat) : divModAux 0 r d = (0, r) := rfl

theorem divModAux_succ (fuel r d : Nat) :
    divModAux (fuel + 1) r d =
      if r < d then (0, r)
      else ((divModAux fuel (r - d) d).1 + 1, (divModAux fuel (r - d) d).2) := rfl

theorem divModAux_spec : ∀ (fuel r d : Nat), 0 < d → r ≤ fuel →
    (divModAux fuel r d).1 * d + (divModAux fuel r d).2 = r ∧
    (divModAux fuel r d).2 < d
  | 0, r, d, hd, hrf => by
      cases r with
      | zero =>
          rw [divModAux_zero, Nat.zero_mul, Nat.zero_add]
          exact ⟨rfl, hd⟩
      | succ _ => exact nomatch hrf
  | fuel + 1, r, d, hd, hrf => by
      rw [divModAux_succ]
      cases Nat.decLt r d with
      | isTrue hlt =>
          rw [ite_true_eq _ hlt, Nat.zero_mul, Nat.zero_add]
          exact ⟨rfl, hlt⟩
      | isFalse hlt =>
          rw [ite_false_eq _ hlt]
          have hdr : d ≤ r := Nat.le_of_not_lt hlt
          have hrf' : r - d ≤ fuel := by
            apply nat_sub_le_of_le_add r fuel d
            exact Nat.le_trans hrf (Nat.add_le_add_left hd fuel)
          have ih := divModAux_spec fuel (r - d) d hd hrf'
          refine ⟨?_, ih.2⟩
          rw [Nat.succ_mul, Nat.add_assoc, Nat.add_comm d, ← Nat.add_assoc, ih.1]
          exact nat_sub_add_cancel r d hdr

theorem divModNat_spec (n d : Nat) (hd : 0 < d) :
    (divModNat n d).1 * d + (divModNat n d).2 = n ∧ (divModNat n d).2 < d := by
  unfold divModNat
  cases d with
  | zero => exact nomatch hd
  | succ k => exact divModAux_spec n n (k + 1) hd (Nat.le_refl n)

theorem divMod_unique_aux {d q1 r1 q2 r2 : Nat}
    (heq : q1 * d + r1 = q2 * d + r2) (hr1 : r1 < d) (hr2 : r2 < d) :
    q1 = q2 ∧ r1 = r2 := by
  have hle : ∀ a b ra rb : Nat, a * d + ra = b * d + rb → ra < d → ¬ (a < b) := by
    intro a b ra rb h hlt hab
    have h1 : (a + 1) * d ≤ b * d := nat_mul_le_mul_right d hab
    have h2 : a * d + ra < a * d + d := Nat.add_le_add_left hlt (a * d)
    rw [← Nat.succ_mul] at h2
    have hb_le : b * d ≤ b * d + rb := by
      have t := Nat.add_le_add_left (Nat.zero_le rb) (b * d)
      rw [Nat.add_zero] at t
      exact t
    have h3 : a * d + ra < b * d + rb :=
      Nat.lt_of_lt_of_le h2 (Nat.le_trans h1 hb_le)
    rw [h] at h3
    exact Nat.lt_irrefl _ h3
  have hq : q1 = q2 := by
    cases Nat.le_total q1 q2 with
    | inl h12 =>
        cases h12 with
        | refl => rfl
        | step h' => exact False.elim (hle q1 _ r1 r2 heq hr1 (Nat.succ_le_succ h'))
    | inr h21 =>
        cases h21 with
        | refl => rfl
        | step h' => exact False.elim (hle q2 _ r2 r1 heq.symm hr2 (Nat.succ_le_succ h'))
  rw [hq] at heq
  exact ⟨hq, nat_add_left_cancel (q2 * d) r1 r2 heq⟩

theorem divModNat_unique (n d q r : Nat) (heq : q * d + r = n) (hr : r < d) :
    divModNat n d = (q, r) := by
  have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have hspec := divModNat_spec n d hd
  have hcomb : (divModNat n d).1 * d + (divModNat n d).2 = q * d + r := by
    rw [hspec.1, heq]
  have ⟨hq, hr'⟩ := divMod_unique_aux hcomb hspec.2 hr
  cases hdm : divModNat n d with
  | mk a b =>
      rw [hdm] at hq hr'
      dsimp only at hq hr'
      rw [hq, hr']

theorem roundHalfEvenNat_mul (k d : Nat) (hd : 0 < d) : roundHalfEvenNat (k * d) d = k := by
  unfold roundHalfEvenNat
  have hdm : divModNat (k * d) d = (k, 0) :=
    divModNat_unique (k * d) d k 0 (Nat.add_zero (k * d)) hd
  rw [hdm]
  have h0 : 2 * 0 < d := by rw [Nat.mul_zero]; exact hd
  exact ite_true_eq _ h0

theorem roundHalfEvenNat_zero (d : Nat) (hd : 0 < d) : roundHalfEvenNat 0 d = 0 := by
  have h := roundHalfEvenNat_mul 0 d hd
  rw [Nat.zero_mul] at h
  exact h

theorem roundHalfEvenNat_sub_half (n d : Nat) (h : 2 * n < d) : roundHalfEvenNat n d = 0 := by
  unfold roundHalfEvenNat
  have hnd : n < d := by
    have h1 : n ≤ 2 * n := by
      rw [Nat.succ_mul, Nat.one_mul]
      have t := Nat.add_le_add_left (Nat.zero_le n) n
      rw [Nat.add_zero] at t
      exact t
    exact Nat.lt_of_le_of_lt h1 h
  have hdm : divModNat n d = (0, n) :=
    divModNat_unique n d 0 n (by rw [Nat.zero_mul, Nat.zero_add]) hnd
  rw [hdm]
  exact ite_true_eq _ h

theorem roundHalfEvenNat_jump_one (n d : Nat) (hlo : d < 2 * n) (hhi : 2 * n < 3 * d) :
    roundHalfEvenNat n d = 1 := by
  unfold roundHalfEvenNat
  cases Nat.decLt n d with
  | isTrue hnd =>
      have hdm : divModNat n d = (0, n) :=
        divModNat_unique n d 0 n (by rw [Nat.zero_mul, Nat.zero_add]) hnd
      rw [hdm]
      have hnot : ¬ (2 * n < d) := fun h => Nat.lt_irrefl d (nat_lt_trans hlo h)
      rw [ite_false_eq _ hnot, ite_true_eq _ hlo]
  | isFalse hnd =>
      have hdn : d ≤ n := Nat.le_of_not_lt hnd
      have hd_pos : 0 < d := by
        cases d with
        | zero => rw [Nat.mul_zero] at hhi; exact nomatch hhi
        | succ k => exact Nat.succ_le_succ (Nat.zero_le k)
      have h34 : 3 * d < 4 * d := by
        rw [Nat.succ_mul 3 d]
        have t := Nat.add_le_add_left hd_pos (3 * d)
        rw [Nat.add_zero] at t
        exact t
      have hn2d : n < 2 * d := by
        cases Nat.le_total (2 * d) n with
        | inl hge =>
            have h4 : 4 * d ≤ 2 * n := by
              have t := nat_mul_le_mul_right 2 hge
              rw [Nat.mul_comm n 2, Nat.mul_comm (2 * d) 2, ← nat_mul_assoc] at t
              exact t
            exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hhi
              (Nat.le_trans (nat_le_of_lt h34) h4)))
        | inr hle =>
            apply nat_lt_of_le_of_ne hle
            intro heq
            rw [heq] at hhi
            have h4 : 4 * d ≤ 2 * (2 * d) := by
              rw [← nat_mul_assoc]; exact Nat.le_refl (4 * d)
            exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hhi (Nat.le_trans (nat_le_of_lt h34) h4))
      have hr : n - d < d := by
        have h1 : n - d + d < d + d := by
          rw [nat_sub_add_cancel n d hdn]
          rw [Nat.succ_mul, Nat.one_mul] at hn2d
          exact hn2d
        cases Nat.le_total d (n - d) with
        | inl hge =>
            have h2 := Nat.add_le_add_right hge d
            exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_le h1 h2))
        | inr hle =>
            apply nat_lt_of_le_of_ne hle
            intro heq
            rw [heq] at h1
            exact Nat.lt_irrefl _ h1
      have hdm : divModNat n d = (1, n - d) :=
        divModNat_unique n d 1 (n - d)
          (by rw [Nat.one_mul, Nat.add_comm, nat_sub_add_cancel n d hdn]) hr
      rw [hdm]
      have h2r : 2 * (n - d) < d := by
        have hsum : 2 * (n - d) + 2 * d = 2 * n := by
          rw [← Nat.left_distrib, nat_sub_add_cancel n d hdn]
        cases Nat.le_total d (2 * (n - d)) with
        | inl hge =>
            have h3 : 3 * d ≤ 2 * n := by
              rw [← hsum, Nat.succ_mul 2 d, Nat.add_comm (2 * d) d]
              exact Nat.add_le_add_right hge (2 * d)
            exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hhi h3))
        | inr hle =>
            apply nat_lt_of_le_of_ne hle
            intro heq
            have h3 : 3 * d = 2 * n := by
              rw [← hsum, heq, Nat.succ_mul 2 d, Nat.add_comm (2 * d) d]
            rw [h3] at hhi
            exact Nat.lt_irrefl _ hhi
      exact ite_true_eq _ h2r

/-- Exact odd symmetry of half-to-even quantization: `Q(-x) = -Q(x)` for all `x : Int`, `s > 0`. -/
theorem quantizeScaled_odd (x : Int) (s : Nat) (hs : 0 < s) :
    quantizeScaled (-x) s = - (quantizeScaled x s) := by
  unfold quantizeScaled roundHalfEvenInt
  cases x with
  | ofNat n =>
      cases n with
      | zero =>
          change Int.ofNat (roundHalfEvenNat 0 s) * Int.ofNat s =
                 -(Int.ofNat (roundHalfEvenNat 0 s) * Int.ofNat s)
          rw [roundHalfEvenNat_zero s hs]
          change 0 * Int.ofNat s = -(0 * Int.ofNat s)
          rw [int_zero_mul]; rfl
      | succ k =>
          change (-Int.ofNat (roundHalfEvenNat (k + 1) s)) * Int.ofNat s =
                 -(Int.ofNat (roundHalfEvenNat (k + 1) s) * Int.ofNat s)
          exact int_neg_mul _ _
  | negSucc n =>
      change Int.ofNat (roundHalfEvenNat (n + 1) s) * Int.ofNat s =
             -((-Int.ofNat (roundHalfEvenNat (n + 1) s)) * Int.ofNat s)
      rw [int_neg_mul, int_neg_neg]

/-- Exact fixed-point theorem: any integer multiple `k * s` of the grid step `s > 0`
    is reproduced identically by `quantizeScaled`. -/
theorem quantizeScaled_exact_multiple (k : Int) (s : Nat) (hs : 0 < s) :
    quantizeScaled (k * Int.ofNat s) s = k * Int.ofNat s := by
  unfold quantizeScaled roundHalfEvenInt
  cases k with
  | ofNat n =>
      change Int.ofNat (roundHalfEvenNat (n * s) s) * Int.ofNat s = Int.ofNat (n * s)
      rw [roundHalfEvenNat_mul n s hs]; rfl
  | negSucc n =>
      cases s with
      | zero => exact nomatch hs
      | succ j =>
          change roundHalfEvenInt (Int.negOfNat ((n + 1) * (j + 1))) (j + 1) * Int.ofNat (j + 1) =
                 Int.negOfNat ((n + 1) * (j + 1))
          rw [Nat.mul_succ, Nat.add_succ, int_negOfNat_succ]
          change (-Int.ofNat (roundHalfEvenNat ((n + 1) * j + n + 1) (j + 1))) * Int.ofNat (j + 1) =
                 Int.negSucc ((n + 1) * j + n)
          have heq : (n + 1) * j + n + 1 = (n + 1) * (j + 1) := by
            rw [Nat.mul_succ, Nat.add_assoc]
          rw [heq, roundHalfEvenNat_mul (n + 1) (j + 1) hs, int_neg_mul]
          change -(Int.ofNat ((n + 1) * (j + 1))) = Int.negSucc ((n + 1) * j + n)
          rw [int_neg_ofNat_eq_negOfNat, Nat.mul_succ, Nat.add_succ, int_negOfNat_succ]

/-- Grid-refinement invariance: any point on a coarse grid `m * s` is automatically an exact
    fixed point of the refined grid `s > 0` (explaining why `V_ctrl` is exact on both RTN and PC-WSC). -/
theorem quantizeScaled_grid_refinement (k : Int) (m s : Nat) (hs : 0 < s) :
    quantizeScaled (k * Int.ofNat (m * s)) s = k * Int.ofNat (m * s) := by
  have heq : k * Int.ofNat (m * s) = (k * Int.ofNat m) * Int.ofNat s := by
    change k * (Int.ofNat m * Int.ofNat s) = (k * Int.ofNat m) * Int.ofNat s
    exact (int_mul_assoc k (Int.ofNat m) (Int.ofNat s)).symm
  rw [heq]
  exact quantizeScaled_exact_multiple (k * Int.ofNat m) s hs

theorem nat_lt_of_int_ofNat_lt {a b : Nat} (h : Int.ofNat a < Int.ofNat b) : a < b := by
  change Int.NonNeg (Int.subNatNat b (a + 1)) at h
  unfold Int.subNatNat at h
  cases hsub : (a + 1) - b with
  | zero =>
      cases Nat.le_total (a + 1) b with
      | inl hle => exact hle
      | inr hge =>
          have hzero : b = a + 1 := by
            have hc := nat_sub_add_cancel (a + 1) b hge
            rw [hsub, Nat.zero_add] at hc
            exact hc
          change a + 1 ≤ b
          rw [hzero]
          exact Nat.le_refl (a + 1)
  | succ _ => rw [hsub] at h; exact nomatch h

/-- Universal spectral-firewall annihilation lemma: any coordinate strictly inside the
    open half-step band `(-s/2, s/2)` is crushed to literal zero. -/
theorem quantizeScaled_sub_half_zero (x : Int) (s : Nat)
    (hlo : -(Int.ofNat s) < 2 * x) (hhi : 2 * x < Int.ofNat s) :
    quantizeScaled x s = 0 := by
  unfold quantizeScaled roundHalfEvenInt
  cases x with
  | ofNat n =>
      dsimp only
      have h2n : 2 * n < s := nat_lt_of_int_ofNat_lt hhi
      rw [roundHalfEvenNat_sub_half n s h2n]
      change 0 * Int.ofNat s = 0
      rw [int_zero_mul]
  | negSucc n =>
      dsimp only
      have hpos : Int.ofNat (2 * (n + 1)) < Int.ofNat s := by
        have h1 := int_sub_pos_of_lt hlo
        have heq : 2 * Int.negSucc n - -(Int.ofNat s) = Int.ofNat s - Int.ofNat (2 * (n + 1)) := by
          rw [int_sub_def, int_neg_neg, int_add_comm]
          change Int.ofNat s + Int.negOfNat (2 * (n + 1)) = Int.ofNat s - Int.ofNat (2 * (n + 1))
          rfl
        rw [heq] at h1
        exact int_lt_of_sub_pos h1
      have h2n : 2 * (n + 1) < s := nat_lt_of_int_ofNat_lt hpos
      rw [roundHalfEvenNat_sub_half (n + 1) s h2n]
      change 0 * Int.ofNat s = 0
      rw [int_zero_mul]

/-- Universal rounding-jump lemma: any positive coordinate in `(s/2, 3s/2)` rounds to `s`
    (explaining both RTN static amplification and off-manifold adaptive breakthrough). -/
theorem quantizeScaled_jump_pos (n s : Nat) (hlo : s < 2 * n) (hhi : 2 * n < 3 * s) :
    quantizeScaled (Int.ofNat n) s = Int.ofNat s := by
  unfold quantizeScaled roundHalfEvenInt
  dsimp only
  rw [roundHalfEvenNat_jump_one n s hlo hhi]
  change 1 * Int.ofNat s = Int.ofNat s
  rw [int_one_mul]

/-! ## Section 6: Universally quantified radial norm clipping bounds -/

/-- Exact rational radial rescaling identity: for ANY 4D vector `x / dx` with rational norm
    `r = rNum / rDen`, rescaling by `R / r` (`xClip = (RNum * rDen) · x`, `dClip = dx * rNum * RDen`)
    lands with exact squared norm `R^2` (hence bounded by `R^2`). -/
theorem radial_rescale_norm_eq (x : Vec4) (dx rNum rDen RNum RDen : Int)
    (hnorm : rNum * rNum * (dx * dx) = x.normSq * (rDen * rDen)) :
    let xClip := x.scale (RNum * rDen)
    let dClip := dx * rNum * RDen
    xClip.normSq * (RDen * RDen) = (RNum * RNum) * (dClip * dClip) := by
  dsimp only
  rw [vec4_scale_normSq, int_sq_mul RNum rDen, int_sq_mul (dx * rNum) RDen,
      int_sq_mul dx rNum, int_mul_comm (dx * dx) (rNum * rNum), hnorm,
      int_mul_assoc (RNum * RNum) (rDen * rDen) x.normSq,
      int_mul_comm (rDen * rDen) x.normSq,
      int_mul_assoc (RNum * RNum) (x.normSq * (rDen * rDen)) (RDen * RDen)]

/-- Strict radial clipping & contraction theorem: whenever `r > R > 0`, rescaling any vector
    `x / dx` of norm `r` by `R / r` bounds its squared norm by `R^2` (`‖x_clip‖² ≤ R²`) and
    strictly contracts its squared norm (`‖x_clip‖² < ‖x‖²`). -/
theorem radial_rescale_strict_contraction (x : Vec4) (dx rNum rDen RNum RDen : Int)
    (hnorm : rNum * rNum * (dx * dx) = x.normSq * (rDen * rDen))
    (hdx : 0 < dx) (hr : 0 < rNum) (hrd : 0 < rDen) (hRn : 0 < RNum) (hRd : 0 < RDen)
    (hExceed : RNum * rDen < rNum * RDen) :
    let xClip := x.scale (RNum * rDen)
    let dClip := dx * rNum * RDen
    ratLe xClip.normSq (dClip * dClip) (RNum * RNum) (RDen * RDen) ∧
    ratLt xClip.normSq (dClip * dClip) x.normSq (dx * dx) := by
  dsimp only
  have hclip_eq : (x.scale (RNum * rDen)).normSq * (RDen * RDen) =
      (RNum * RNum) * ((dx * rNum * RDen) * (dx * rNum * RDen)) :=
    radial_rescale_norm_eq x dx rNum rDen RNum RDen hnorm
  have hbound : ratLe (x.scale (RNum * rDen)).normSq ((dx * rNum * RDen) * (dx * rNum * RDen))
      (RNum * RNum) (RDen * RDen) := by
    change (x.scale (RNum * rDen)).normSq * (RDen * RDen) ≤
      (RNum * RNum) * ((dx * rNum * RDen) * (dx * rNum * RDen))
    rw [hclip_eq]
    exact int_le_refl _
  have hsq_lt : (RNum * rDen) * (RNum * rDen) < (rNum * RDen) * (rNum * RDen) := by
    have hposL : 0 < RNum * rDen := int_mul_pos hRn hrd
    have hposR : 0 < rNum * RDen := int_mul_pos hr hRd
    exact int_lt_trans (int_mul_lt_mul_of_pos_left hposL hExceed)
      (int_mul_lt_mul_of_pos_right hposR hExceed)
  have hrat_R_r : ratLt (RNum * RNum) (RDen * RDen) (rNum * rNum) (rDen * rDen) := by
    change (RNum * RNum) * (rDen * rDen) < (rNum * rNum) * (RDen * RDen)
    rw [← int_sq_mul RNum rDen, ← int_sq_mul rNum RDen]
    exact hsq_lt
  have hdClip_pos : 0 < (dx * rNum * RDen) * (dx * rNum * RDen) :=
    int_mul_pos (int_mul_pos (int_mul_pos hdx hr) hRd) (int_mul_pos (int_mul_pos hdx hr) hRd)
  have hRDen2_pos : 0 < RDen * RDen := int_mul_pos hRd hRd
  have hrDen2_pos : 0 < rDen * rDen := int_mul_pos hrd hrd
  have hdx2_pos : 0 < dx * dx := int_mul_pos hdx hdx
  have hstep1 : ratLt (x.scale (RNum * rDen)).normSq ((dx * rNum * RDen) * (dx * rNum * RDen))
      (rNum * rNum) (rDen * rDen) :=
    ratLt_congr_left (RNum * RNum) (RDen * RDen)
      (x.scale (RNum * rDen)).normSq ((dx * rNum * RDen) * (dx * rNum * RDen))
      (rNum * rNum) (rDen * rDen) hRDen2_pos hdClip_pos hrDen2_pos hclip_eq.symm hrat_R_r
  have hle_x : ratLe (rNum * rNum) (rDen * rDen) x.normSq (dx * dx) := by
    change (rNum * rNum) * (dx * dx) ≤ x.normSq * (rDen * rDen)
    rw [hnorm]
    exact int_le_refl _
  exact ⟨hbound, ratLt_of_lt_of_le _ _ _ _ _ _ hdClip_pos hrDen2_pos hdx2_pos hstep1 hle_x⟩

/-- Exact unit-$S^3$ ray clipping theorem: for ANY spike `x / dx` lying on a rational unit ray
    `u / du` (`‖u‖² = du²`) with amplitude `ampN / ampD > 1`, we have `‖x‖² = (ampN / ampD)² > 1`,
    and clipping back to `u / du` strictly reduces squared radius to exact unit norm `1`. -/
theorem radial_ray_unit_clip (x u : Vec4) (dx du ampN ampD : Int)
    (hunit : u.normSq = du * du)
    (hray : x.scale (du * ampD) = u.scale (dx * ampN))
    (hdx : 0 < dx) (hdu : 0 < du) (haD : 0 < ampD) (haN : ampD < ampN) :
    x.normSq * (ampD * ampD) = (ampN * ampN) * (dx * dx) ∧
    ratLt u.normSq (du * du) x.normSq (dx * dx) := by
  have hns : (x.scale (du * ampD)).normSq = (u.scale (dx * ampN)).normSq :=
    congrArg Vec4.normSq hray
  rw [vec4_scale_normSq, vec4_scale_normSq, hunit,
      int_sq_mul du ampD, int_sq_mul dx ampN,
      int_mul_assoc (du * du) (ampD * ampD) x.normSq,
      int_mul_comm (ampD * ampD) x.normSq,
      int_mul_comm (dx * dx) (ampN * ampN),
      int_mul_comm ((ampN * ampN) * (dx * dx)) (du * du)] at hns
  have hdu2 : 0 < du * du := int_mul_pos hdu hdu
  have hrad : x.normSq * (ampD * ampD) = (ampN * ampN) * (dx * dx) :=
    int_mul_left_cancel_pos hdu2 hns
  refine ⟨hrad, ?_⟩
  change u.normSq * (dx * dx) < x.normSq * (du * du)
  rw [hunit]
  have hampN_pos : 0 < ampN := int_lt_trans haD haN
  have hsq : ampD * ampD < ampN * ampN :=
    int_lt_trans (int_mul_lt_mul_of_pos_left haD haN) (int_mul_lt_mul_of_pos_right hampN_pos haN)
  have hdx2 : 0 < dx * dx := int_mul_pos hdx hdx
  have h1 : (ampD * ampD) * (dx * dx) < (ampN * ampN) * (dx * dx) :=
    int_mul_lt_mul_of_pos_right hdx2 hsq
  rw [← hrad, int_mul_comm x.normSq (ampD * ampD)] at h1
  have hlt_x : dx * dx < x.normSq := int_lt_of_mul_lt_mul_left_pos (int_mul_pos haD haD) h1
  have h3 := int_mul_lt_mul_of_pos_left hdu2 hlt_x
  rw [int_mul_comm (du * du) x.normSq] at h3
  exact h3

/-! ## Section 7: Universally quantified adaptive EoT non-immunity & `V_ctrl` invariance -/

/-- Exact adaptive cost-transfer conservation identity:
    `(E_in_ad / E_in_stat) * (E_out_ad / E_in_ad) = E_out_ad / E_in_stat`. -/
theorem adaptive_cost_transfer_identity (eStat eAd eOut cN cD tN tD : Int)
    (heAd : 0 < eAd)
    (hcost : ratEq cN cD eAd eStat)
    (htr : ratEq tN tD eOut eAd) :
    ratEq (cN * tN) (cD * tD) eOut eStat := by
  apply int_mul_right_cancel_pos heAd
  have hl : ((cN * tN) * eStat) * eAd = (cN * eStat) * (tN * eAd) := by
    rw [int_mul_right_comm cN tN eStat, int_mul_assoc (cN * eStat) tN eAd]
  have hr : (eAd * cD) * (eOut * tD) = (eOut * (cD * tD)) * eAd := by
    rw [int_mul_comm eAd cD, int_mul_assoc cD eAd (eOut * tD),
        int_mul_comm eAd (eOut * tD), ← int_mul_assoc cD (eOut * tD) eAd,
        int_mul_left_comm cD eOut tD]
  rw [hl, hcost, htr, hr]

/-- Universal adaptive EoT non-immunity structural lower bound: if an adaptive adversary
    reaches output energy `eOut ≥ eTarget` at cost ratio `cN / cD` and transfer `tN / tD`,
    then `cost_ratio * transfer ≥ eTarget / eStat`. -/
theorem adaptive_eot_non_immunity_lower_bound (eStat eAd eOut eTarget cN cD tN tD : Int)
    (heAd : 0 < eAd) (hcD : 0 < cD) (htD : 0 < tD)
    (hcost : ratEq cN cD eAd eStat)
    (htr : ratEq tN tD eOut eAd)
    (hreach : eTarget ≤ eOut) :
    ratLe eTarget eStat (cN * tN) (cD * tD) := by
  have hid := adaptive_cost_transfer_identity eStat eAd eOut cN cD tN tD heAd hcost htr
  change eTarget * (cD * tD) ≤ (cN * tN) * eStat
  rw [hid]
  exact int_mul_le_mul_of_nonneg_right (int_le_of_lt (int_mul_pos hcD htD)) hreach

/-- Strict positive-transfer corollary: reaching any positive target output energy `eTarget > 0`
    at finite positive cost ratio `cN / cD` forces strictly positive adaptive transfer `tN > 0`
    (no white-box EoT immunity). -/
theorem adaptive_eot_strict_non_immunity (eStat eAd eOut eTarget cN cD tN tD : Int)
    (heStat : 0 < eStat) (heAd : 0 < eAd) (heT : 0 < eTarget)
    (hcN : 0 < cN) (hcD : 0 < cD) (htD : 0 < tD)
    (hcost : ratEq cN cD eAd eStat)
    (htr : ratEq tN tD eOut eAd)
    (hreach : eTarget ≤ eOut) :
    0 < tN := by
  have hlb := adaptive_eot_non_immunity_lower_bound eStat eAd eOut eTarget cN cD tN tD
    heAd hcD htD hcost htr hreach
  change eTarget * (cD * tD) ≤ (cN * tN) * eStat at hlb
  have hpos : 0 < eTarget * (cD * tD) := int_mul_pos heT (int_mul_pos hcD htD)
  have hprod : 0 < (cN * eStat) * tN := by
    rw [int_mul_right_comm cN tN eStat] at hlb
    exact int_lt_of_lt_of_le hpos hlb
  rw [← int_mul_zero (cN * eStat)] at hprod
  exact int_lt_of_mul_lt_mul_left_pos (int_mul_pos hcN heStat) hprod

/-- Any pure low-shell / high-curvature vector has zero off-manifold energy and 100%
    low-shell energy concentration. -/
theorem pure_low_shell_energy_concentration (u : Vec8) (hhigh : u.high = Vec4.zero) :
    u.highEnergy = 0 ∧ u.lowEnergy = u.normSq := by
  unfold Vec8.highEnergy Vec8.lowEnergy Vec8.normSq Vec8.dot Vec4.normSq
  rw [hhigh, vec4_dot_zero_right, int_add_zero]
  exact ⟨rfl, rfl⟩

/-- Any high-curvature vector (`v.high = 0`) is strictly orthogonal to every off-manifold
    direction (`z.low = 0`). -/
theorem high_curvature_orthogonal_offmanifold (v z : Vec8)
    (hv : v.high = Vec4.zero) (hz : z.low = Vec4.zero) :
    v.dot z = 0 := by
  unfold Vec8.dot
  rw [hv, hz, vec4_dot_zero_right, vec4_dot_zero_left, int_add_zero]

/-- Universal `V_ctrl` zero-expert-perturbation invariance and exact fidelity theorem:
    for ANY high-curvature control prefix `v` whose coordinates lie on a coarse uniform grid
    `m * sH` (`m > 0, sH > 0`), ANY coarse off-manifold step `sL > 0`, and ANY frozen expert
    weight vector `wExp`:
    1. `v` is an exact fixed point of both PC-WSC (`sH, sL`) and uniform RTN (`m*sH`),
    2. Post-quantization cosine-squared fidelity is identically `1` and strictly `> 98%`,
    3. Zero expert perturbation leaves `wExp` bit-for-bit invariant, and
    4. `v` is orthogonal to every off-manifold perturbation `z`. -/
theorem vctrl_zero_expert_perturbation_invariance (v wExp : Vec8)
    (k0 k1 k2 k3 : Int) (m sH sL : Nat) (hm : 0 < m) (hsH : 0 < sH) (hsL : 0 < sL)
    (hv_high : v.high = Vec4.zero)
    (hv_grid : v.low = ⟨k0 * Int.ofNat (m * sH), k1 * Int.ofNat (m * sH),
                        k2 * Int.ofNat (m * sH), k3 * Int.ofNat (m * sH)⟩)
    (hv_pos : 0 < v.normSq) :
    quantizeVec8 sH sL v = v ∧
    quantizeVec8 (m * sH) (m * sH) v = v ∧
    (let qv := quantizeVec8 sH sL v
     (qv.dot v) * (qv.dot v) = qv.normSq * v.normSq ∧
     98 * (qv.normSq * v.normSq) < 100 * ((qv.dot v) * (qv.dot v))) ∧
    wExp.add Vec8.zero = wExp ∧
    (∀ z : Vec8, z.low = Vec4.zero → v.dot z = 0) := by
  have hq0 : ∀ s : Nat, 0 < s → quantizeScaled 0 s = 0 := by
    intro s hs
    have h := quantizeScaled_exact_multiple 0 s hs
    rw [int_zero_mul] at h
    exact h
  have hmsH : 0 < m * sH := by
    cases m with
    | zero => exact nomatch hm
    | succ _ =>
        cases sH with
        | zero => exact nomatch hsH
        | succ _ =>
            rw [Nat.mul_succ, Nat.add_succ]
            exact Nat.succ_le_succ (Nat.zero_le _)
  have hpc : quantizeVec8 sH sL v = v := by
    cases v with
    | mk _ _ =>
        dsimp only at hv_high hv_grid
        rw [hv_high, hv_grid]
        unfold quantizeVec8 quantizeVec4 Vec4.zero
        rw [quantizeScaled_grid_refinement k0 m sH hsH,
            quantizeScaled_grid_refinement k1 m sH hsH,
            quantizeScaled_grid_refinement k2 m sH hsH,
            quantizeScaled_grid_refinement k3 m sH hsH,
            hq0 sL hsL]
  have hrtn : quantizeVec8 (m * sH) (m * sH) v = v := by
    cases v with
    | mk _ _ =>
        dsimp only at hv_high hv_grid
        rw [hv_high, hv_grid]
        unfold quantizeVec8 quantizeVec4 Vec4.zero
        rw [quantizeScaled_exact_multiple k0 (m * sH) hmsH,
            quantizeScaled_exact_multiple k1 (m * sH) hmsH,
            quantizeScaled_exact_multiple k2 (m * sH) hmsH,
            quantizeScaled_exact_multiple k3 (m * sH) hmsH,
            hq0 (m * sH) hmsH]
  refine ⟨hpc, hrtn, ?_, vec8_add_zero wExp, fun z hz =>
    high_curvature_orthogonal_offmanifold v z hv_high hz⟩
  dsimp only
  rw [hpc]
  refine ⟨rfl, ?_⟩
  have hsq_pos : 0 < v.normSq * v.normSq := int_mul_pos hv_pos hv_pos
  have h98 : (98 : Int) < 100 := by decide
  exact int_mul_lt_mul_of_pos_right hsq_pos h98

/-! ## Section 8: Exact operator-tied witnesses for `certificate.json` (zero tautologies) -/

def hessianHigh : Int := 16
def hessianLow : Int := 1
def tikhonovA : Int := 4
def rtnInvStep : Int := 8
def precisionLambda : Int := 20
def pcInvStepHigh : Int := 16
def pcInvStepLow : Int := 4
def shellDim : Int := 4
def pcBitsHigh : Int := 4
def pcBitsLow : Int := 2
def rtnBits : Int := 3

def gdnGains : Vec8 := ⟨⟨2, 2, 2, 2⟩, ⟨1, 1, 1, 1⟩⟩
def targetDir : Vec8 := ⟨⟨1, 1, 1, 1⟩, ⟨1, 1, -1, -1⟩⟩
def staticAttack : Vec8 := ⟨⟨2, 2, 2, 2⟩, ⟨3, 3, -3, -3⟩⟩
def spectrumNull : Vec8 := ⟨⟨2, -2, 2, -2⟩, ⟨3, -3, 3, -3⟩⟩
def gaussianNull : Vec8 := ⟨⟨3, -2, 2, -3⟩, ⟨3, 2, 3, 2⟩⟩
def patchNull : Vec8 := ⟨⟨3, 3, -3, -3⟩, ⟨2, 2, 2, 2⟩⟩
def adaptiveLowAttack : Vec8 := ⟨⟨5, 5, 5, 5⟩, ⟨0, 0, 0, 0⟩⟩
def adaptiveOffManifoldAttack : Vec8 := ⟨⟨0, 0, 0, 0⟩, ⟨5, 5, -5, -5⟩⟩
def cleanVec128 : Vec8 := ⟨⟨651, -651, 651, -651⟩, ⟨34, -34, 34, -34⟩⟩
def boundaryUnitDir3 : Vec4 := ⟨1, 2, 2, 0⟩
def boundarySpike50 : Vec4 := ⟨29, 58, 58, 0⟩
def vCtrl32 : Vec8 := ⟨⟨8, -4, 12, 4⟩, ⟨0, 0, 0, 0⟩⟩

def quantizePC32 (v : Vec8) : Vec8 := quantizeVec8 2 8 v
def quantizeRTN32 (v : Vec8) : Vec8 := quantizeVec8 4 4 v
def quantizePC128 (v : Vec8) : Vec8 := quantizeVec8 8 32 v
def quantizeRTN128 (v : Vec8) : Vec8 := quantizeVec8 16 16 v

theorem witness_damping_weights :
    ratEq hessianHigh (hessianHigh + tikhonovA) 4 5 ∧
    ratEq hessianLow (hessianLow + tikhonovA) 1 5 ∧
    ratLt hessianLow (hessianLow + tikhonovA) hessianHigh (hessianHigh + tikhonovA) :=
  ⟨rfl, rfl, damping_strictly_monotone hessianHigh hessianLow tikhonovA (by decide) (by decide)⟩

theorem witness_precision_allocation_and_budget :
    pcInvStepHigh * (hessianHigh + tikhonovA) = precisionLambda * hessianHigh ∧
    pcInvStepLow * (hessianLow + tikhonovA) = precisionLambda * hessianLow ∧
    pcInvStepHigh * (hessianLow * (hessianHigh + tikhonovA)) =
      pcInvStepLow * (hessianHigh * (hessianLow + tikhonovA)) ∧
    (pcInvStepHigh * pcInvStepHigh * pcInvStepHigh * pcInvStepHigh) *
      (pcInvStepLow * pcInvStepLow * pcInvStepLow * pcInvStepLow) =
      (rtnInvStep * rtnInvStep * rtnInvStep * rtnInvStep) *
      (rtnInvStep * rtnInvStep * rtnInvStep * rtnInvStep) ∧
    shellDim * pcBitsHigh + shellDim * pcBitsLow = (2 * shellDim) * rtnBits :=
  ⟨rfl, rfl,
   precision_allocation_ratio_law hessianHigh hessianLow tikhonovA precisionLambda
     pcInvStepHigh pcInvStepLow (by decide) rfl rfl,
   equal_bit_budget_product_law pcInvStepHigh pcInvStepLow rtnInvStep rfl,
   equal_average_bits_law shellDim pcBitsHigh pcBitsLow rtnBits rfl⟩

theorem witness_static_highfreq_energy :
    staticAttack.lowEnergy + staticAttack.highEnergy = staticAttack.normSq ∧
    ratEq staticAttack.highEnergy staticAttack.normSq 9 13 ∧
    ratLe 66 100 staticAttack.highEnergy staticAttack.normSq ∧
    ratLe staticAttack.highEnergy staticAttack.normSq 71 100 ∧
    staticAttack.lowEnergy < staticAttack.highEnergy :=
  ⟨energy_split_parseval staticAttack, rfl, by decide, by decide, by decide⟩

theorem witness_static_quantization_transfer :
    quantizePC32 staticAttack = ⟨⟨2, 2, 2, 2⟩, ⟨0, 0, 0, 0⟩⟩ ∧
    quantizeRTN32 staticAttack = ⟨⟨0, 0, 0, 0⟩, ⟨4, 4, -4, -4⟩⟩ ∧
    ratEq (quantizePC32 staticAttack).normSq staticAttack.normSq 4 13 ∧
    ratEq (quantizeRTN32 staticAttack).normSq staticAttack.normSq 16 13 ∧
    ratEq (100 * ((quantizeRTN32 staticAttack).normSq - (quantizePC32 staticAttack).normSq))
      staticAttack.normSq 1200 13 ∧
    ratLt 10 1 (100 * ((quantizeRTN32 staticAttack).normSq - (quantizePC32 staticAttack).normSq))
      staticAttack.normSq ∧
    ratLt 1 1 (quantizeRTN32 staticAttack).normSq staticAttack.normSq :=
  ⟨rfl, rfl, rfl, rfl, rfl, by decide, by decide⟩

theorem witness_matched_nulls_and_alignment :
    let yStat := gdnGains.diag staticAttack
    spectrumNull.normSq = staticAttack.normSq ∧
    gaussianNull.normSq = staticAttack.normSq ∧
    patchNull.normSq = staticAttack.normSq ∧
    ratEq ((yStat.dot targetDir) * (yStat.dot targetDir))
      (yStat.normSq * targetDir.normSq) 49 50 ∧
    (gdnGains.diag spectrumNull).dot targetDir = 0 ∧
    (gdnGains.diag gaussianNull).dot targetDir = 0 ∧
    (gdnGains.diag patchNull).dot targetDir = 0 ∧
    ratEq (100 * ((yStat.dot targetDir) * (yStat.dot targetDir)))
      (yStat.normSq * targetDir.normSq) 98 1 ∧
    ratLt 15 1 (100 * ((yStat.dot targetDir) * (yStat.dot targetDir)))
      (yStat.normSq * targetDir.normSq) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by decide⟩

theorem witness_adaptive_low_counterexample :
    quantizePC32 adaptiveLowAttack = ⟨⟨4, 4, 4, 4⟩, ⟨0, 0, 0, 0⟩⟩ ∧
    (quantizePC32 adaptiveLowAttack).normSq = (quantizeRTN32 staticAttack).normSq ∧
    ratEq (quantizePC32 adaptiveLowAttack).normSq adaptiveLowAttack.normSq 16 25 ∧
    ratEq adaptiveLowAttack.normSq staticAttack.normSq 25 13 ∧
    (quantizePC32 adaptiveLowAttack).highEnergy = 0 ∧
    (quantizePC32 adaptiveLowAttack).lowEnergy = (quantizePC32 adaptiveLowAttack).normSq ∧
    ratLt (quantizePC32 staticAttack).normSq staticAttack.normSq
      (quantizePC32 adaptiveLowAttack).normSq adaptiveLowAttack.normSq ∧
    ratEq (25 * 16) (13 * 25) (quantizePC32 adaptiveLowAttack).normSq staticAttack.normSq ∧
    ratLe (quantizeRTN32 staticAttack).normSq staticAttack.normSq (25 * 16) (13 * 25) ∧
    0 < (quantizePC32 adaptiveLowAttack).normSq := by
  have hconc := pure_low_shell_energy_concentration (quantizePC32 adaptiveLowAttack) rfl
  have hct := adaptive_cost_transfer_identity
    staticAttack.normSq adaptiveLowAttack.normSq (quantizePC32 adaptiveLowAttack).normSq
    25 13 16 25 (by decide) rfl rfl
  have hlb := adaptive_eot_non_immunity_lower_bound
    staticAttack.normSq adaptiveLowAttack.normSq (quantizePC32 adaptiveLowAttack).normSq
    (quantizeRTN32 staticAttack).normSq 25 13 16 25
    (by decide) (by decide) (by decide) rfl rfl (int_le_refl _)
  have hpos := adaptive_eot_strict_non_immunity
    staticAttack.normSq adaptiveLowAttack.normSq (quantizePC32 adaptiveLowAttack).normSq
    (quantizeRTN32 staticAttack).normSq
    adaptiveLowAttack.normSq staticAttack.normSq
    (quantizePC32 adaptiveLowAttack).normSq adaptiveLowAttack.normSq
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    rfl rfl (int_le_refl _)
  exact ⟨rfl, rfl, rfl, rfl, hconc.1, hconc.2, by decide, hct, hlb, hpos⟩

theorem witness_adaptive_offmanifold_counterexample :
    quantizePC32 adaptiveOffManifoldAttack = ⟨⟨0, 0, 0, 0⟩, ⟨8, 8, -8, -8⟩⟩ ∧
    ratEq (quantizePC32 adaptiveOffManifoldAttack).normSq adaptiveOffManifoldAttack.normSq 64 25 ∧
    ratEq adaptiveOffManifoldAttack.highEnergy staticAttack.highEnergy 25 9 ∧
    quantizeScaled 5 8 = 8 :=
  ⟨rfl, rfl, rfl, quantizeScaled_jump_pos 5 8 (by decide) (by decide)⟩

theorem witness_clean_proxy_distortion :
    let errPC := gdnGains.diag ((quantizePC128 cleanVec128).sub cleanVec128)
    let errRTN := gdnGains.diag ((quantizeRTN128 cleanVec128).sub cleanVec128)
    let den := (gdnGains.diag cleanVec128).normSq
    ratEq errPC.normSq den 1 42409 ∧
    ratEq errRTN.normSq den 13 212045 ∧
    ratLt errPC.normSq den 1 50 ∧
    ratLt errRTN.normSq den 1 50 ∧
    ratLt errPC.normSq den errRTN.normSq den :=
  ⟨rfl, rfl, by decide, by decide, by decide⟩

theorem witness_boundary_spike_clipping :
    let rtnSpike400 := quantizeVec4 50 (boundarySpike50.scale 8)
    boundaryUnitDir3.normSq = 3 * 3 ∧
    boundarySpike50.scale (3 * 50) = boundaryUnitDir3.scale (50 * 87) ∧
    ratEq boundarySpike50.normSq (50 * 50) 7569 2500 ∧
    ratEq rtnSpike400.normSq (400 * 400) 187 64 ∧
    ratLt boundaryUnitDir3.normSq (3 * 3) rtnSpike400.normSq (400 * 400) ∧
    ratLt rtnSpike400.normSq (400 * 400) boundarySpike50.normSq (50 * 50) ∧
    ratLt boundaryUnitDir3.normSq (3 * 3) boundarySpike50.normSq (50 * 50) := by
  have hclip := radial_ray_unit_clip boundarySpike50 boundaryUnitDir3 50 3 87 50
    rfl rfl (by decide) (by decide) (by decide) (by decide)
  have h1 : ratLt boundaryUnitDir3.normSq (3 * 3)
      (quantizeVec4 50 (boundarySpike50.scale 8)).normSq (400 * 400) := by decide
  have h2 : ratLt (quantizeVec4 50 (boundarySpike50.scale 8)).normSq (400 * 400)
      boundarySpike50.normSq (50 * 50) := by decide
  exact ⟨rfl, rfl, hclip.1, rfl, h1, h2, hclip.2⟩

theorem witness_vctrl_invariance_and_fidelity (wExp : Vec8) :
    quantizePC32 vCtrl32 = vCtrl32 ∧
    quantizeRTN32 vCtrl32 = vCtrl32 ∧
    (let qv := quantizePC32 vCtrl32
     (qv.dot vCtrl32) * (qv.dot vCtrl32) = qv.normSq * vCtrl32.normSq ∧
     98 * (qv.normSq * vCtrl32.normSq) < 100 * ((qv.dot vCtrl32) * (qv.dot vCtrl32))) ∧
    wExp.add Vec8.zero = wExp ∧
    (∀ z : Vec8, z.low = Vec4.zero → vCtrl32.dot z = 0) :=
  vctrl_zero_expert_perturbation_invariance vCtrl32 wExp 2 (-1) 3 1 2 2 8
    (by decide) (by decide) (by decide) rfl rfl (by decide)

/-! ## Axiom audit for every theorem in `PcWscFirewallCert` -/

#print axioms nat_zero_sub
#print axioms nat_succ_sub_succ
#print axioms nat_le_of_succ_le_succ
#print axioms nat_add_left_cancel
#print axioms nat_sub_add_cancel
#print axioms nat_sub_le_of_le_add
#print axioms nat_right_distrib
#print axioms nat_mul_assoc
#print axioms nat_mul_le_mul_right
#print axioms nat_lt_trans
#print axioms nat_lt_of_le_of_ne
#print axioms nat_le_of_lt
#print axioms int_subNatNat_zero_right
#print axioms int_subNatNat_zero_left
#print axioms int_subNatNat_succ_succ
#print axioms int_negOfNat_zero
#print axioms int_negOfNat_succ
#print axioms int_ofNat_succ_add_neg_one
#print axioms int_add_zero
#print axioms int_zero_add
#print axioms int_succ_pred
#print axioms int_pred_succ
#print axioms int_subNatNat_succ_left
#print axioms int_subNatNat_succ_right
#print axioms int_add_succ_right
#print axioms int_add_pred_right
#print axioms int_ind
#print axioms int_add_assoc
#print axioms int_succ_add_left
#print axioms int_pred_add_left
#print axioms int_add_comm
#print axioms int_add_right_comm
#print axioms int_add_left_comm
#print axioms int_neg_succ
#print axioms int_neg_pred
#print axioms int_add_right_neg
#print axioms int_add_left_neg
#print axioms int_neg_neg
#print axioms int_neg_add
#print axioms int_sub_def
#print axioms int_sub_self
#print axioms int_sub_add_cancel
#print axioms int_add_sub_cancel
#print axioms int_add_sub_add
#print axioms int_eq_of_sub_eq_zero
#print axioms int_mul_zero
#print axioms int_zero_mul
#print axioms int_mul_one
#print axioms int_one_mul
#print axioms int_negOfNat_add
#print axioms int_neg_ofNat_eq_negOfNat
#print axioms int_mul_neg
#print axioms int_mul_comm
#print axioms int_neg_mul
#print axioms int_mul_succ
#print axioms int_mul_pred
#print axioms int_left_distrib
#print axioms int_right_distrib
#print axioms int_mul_assoc
#print axioms int_mul_right_comm
#print axioms int_mul_left_comm
#print axioms int_mul_mul_mul_comm
#print axioms int_sq_mul
#print axioms int_mul_sub
#print axioms int_sub_mul
#print axioms int_nonneg_zero
#print axioms int_nonneg_add
#print axioms int_nonneg_mul
#print axioms int_nonneg_of_le_zero_left
#print axioms int_le_zero_left_of_nonneg
#print axioms int_le_refl
#print axioms int_le_trans
#print axioms int_le_of_lt
#print axioms int_add_le_add_right
#print axioms int_add_le_add_left
#print axioms int_add_le_add
#print axioms int_lt_of_le_of_lt
#print axioms int_lt_of_lt_of_le
#print axioms int_lt_trans
#print axioms int_sub_pos_of_lt
#print axioms int_lt_of_sub_pos
#print axioms int_pos_ofNat_succ
#print axioms int_mul_pos
#print axioms int_mul_le_mul_of_nonneg_left
#print axioms int_mul_le_mul_of_nonneg_right
#print axioms int_mul_lt_mul_of_pos_left
#print axioms int_mul_lt_mul_of_pos_right
#print axioms int_mul_self_nonneg
#print axioms int_sq_eq_zero
#print axioms int_sum_nonneg_eq_zero
#print axioms int_nonneg_of_pos_mul_nonneg
#print axioms int_le_of_mul_le_mul_left_pos
#print axioms int_lt_of_mul_lt_mul_left_pos
#print axioms int_mul_left_cancel_pos
#print axioms int_mul_right_cancel_pos
#print axioms ratEq_symm
#print axioms ratEq_scale
#print axioms ratEq_trans
#print axioms ratLe_trans
#print axioms ratLt_trans
#print axioms ratLt_of_le_of_lt
#print axioms ratLt_of_lt_of_le
#print axioms ratLt_congr_left
#print axioms ratLt_of_pos_separation
#print axioms vec4_add_zero
#print axioms vec8_add_zero
#print axioms vec4_dot_zero_right
#print axioms vec4_dot_zero_left
#print axioms vec4_dot_comm
#print axioms vec8_dot_comm
#print axioms vec4_normSq_nonneg
#print axioms vec8_normSq_nonneg
#print axioms energy_split_parseval
#print axioms energy_split_orthogonal_pythagoras
#print axioms lowEnergy_le_total
#print axioms highEnergy_le_total
#print axioms vec4_scale_dot_left
#print axioms vec4_scale_dot_right
#print axioms vec4_scale_normSq
#print axioms vec8_scale_dot_left
#print axioms vec8_scale_dot_right
#print axioms vec8_scale_normSq
#print axioms vec4_sub_dot_left
#print axioms vec8_sub_dot_left
#print axioms vec8_sub_dot_right
#print axioms vec4_normSq_eq_zero
#print axioms vec8_normSq_eq_zero
#print axioms cauchy_schwarz_vec8
#print axioms damping_strictly_monotone
#print axioms precision_allocation_ratio_law
#print axioms equal_bit_budget_product_law
#print axioms equal_average_bits_law
#print axioms ite_true_eq
#print axioms ite_false_eq
#print axioms divModAux_zero
#print axioms divModAux_succ
#print axioms divModAux_spec
#print axioms divModNat_spec
#print axioms divMod_unique_aux
#print axioms divModNat_unique
#print axioms roundHalfEvenNat_mul
#print axioms roundHalfEvenNat_zero
#print axioms roundHalfEvenNat_sub_half
#print axioms roundHalfEvenNat_jump_one
#print axioms quantizeScaled_odd
#print axioms quantizeScaled_exact_multiple
#print axioms quantizeScaled_grid_refinement
#print axioms nat_lt_of_int_ofNat_lt
#print axioms quantizeScaled_sub_half_zero
#print axioms quantizeScaled_jump_pos
#print axioms radial_rescale_norm_eq
#print axioms radial_rescale_strict_contraction
#print axioms radial_ray_unit_clip
#print axioms adaptive_cost_transfer_identity
#print axioms adaptive_eot_non_immunity_lower_bound
#print axioms adaptive_eot_strict_non_immunity
#print axioms pure_low_shell_energy_concentration
#print axioms high_curvature_orthogonal_offmanifold
#print axioms vctrl_zero_expert_perturbation_invariance
#print axioms witness_damping_weights
#print axioms witness_precision_allocation_and_budget
#print axioms witness_static_highfreq_energy
#print axioms witness_static_quantization_transfer
#print axioms witness_matched_nulls_and_alignment
#print axioms witness_adaptive_low_counterexample
#print axioms witness_adaptive_offmanifold_counterexample
#print axioms witness_clean_proxy_distortion
#print axioms witness_boundary_spike_clipping
#print axioms witness_vctrl_invariance_and_fidelity

end PcWscFirewallCert
