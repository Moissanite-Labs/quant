import Init
namespace ProKvFwhtExact

/- Constructive arithmetic adapted from pcwsc-spectral-firewall-vctrl,
   PcWscFirewallCert.lean, section 1. -/
theorem nat_zero_sub : ∀ (m : Nat), 0 - m = 0
  | 0 => rfl
  | m + 1 => by rw [Nat.sub_succ, nat_zero_sub m]; rfl

theorem nat_succ_sub_succ : ∀ (n m : Nat), (n + 1) - (m + 1) = n - m
  | _, 0 => rfl
  | n, m + 1 => by
      rw [Nat.sub_succ, Nat.sub_succ]
      exact congrArg Nat.pred (nat_succ_sub_succ n m)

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

theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← int_mul_assoc, int_mul_comm a b, int_mul_assoc]

theorem int_mul_mul_mul_comm (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [int_mul_assoc, int_mul_left_comm b c d, ← int_mul_assoc]

theorem int_sq_mul (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) :=
  int_mul_mul_mul_comm a b a b

theorem int_mul_sub (x y z : Int) : x * (y - z) = x * y - x * z := by
  rw [int_sub_def, int_left_distrib, int_mul_neg, ← int_sub_def]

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

theorem two_mul (x : Int) : 2 * x = x + x := by
  change (1 + 1 : Int) * x = _
  rw [int_right_distrib, int_one_mul]

theorem four_mul (x : Int) : 4 * x = 2 * x + 2 * x :=
  int_right_distrib 2 2 x

theorem moveLeft (a b c : Int) (h : a = c + b) : a + -b = c := by
  rw [h, int_add_assoc, int_add_right_neg, int_add_zero]

theorem moveRight (a b c : Int) (h : a + c = b) : a = b + -c := by
  rw [← h, int_add_assoc, int_add_right_neg, int_add_zero]

theorem pullNeg (a b c : Int) : a + (b + -c) = (a+b) + -c :=
  (int_add_assoc a b (-c)).symm

theorem balance (a b c d : Int) (h : a + d = c + b) : a + -b = c + -d := by
  apply moveLeft
  apply Eq.trans (moveRight a (c+b) d h)
  exact int_add_right_comm c b (-d)

/- Normalise the two sides separately so simplification never rewrites
   an equality of integers to an equivalent proposition. -/
local macro "poly" : tactic => `(tactic| (
  try conv => lhs; simp only [four_mul, two_mul]
  try conv => rhs; simp only [four_mul, two_mul]
  try conv => lhs; simp only [int_sub_def, int_left_distrib, int_right_distrib,
    int_neg_add, int_neg_mul, int_mul_neg, int_neg_neg, int_mul_zero, int_zero_mul,
    int_mul_one, int_one_mul, int_add_zero, int_zero_add, int_mul_assoc, int_mul_comm,
    int_mul_left_comm, int_add_assoc, int_add_comm, int_add_left_comm]
  try conv => rhs; simp only [int_sub_def, int_left_distrib, int_right_distrib,
    int_neg_add, int_neg_mul, int_mul_neg, int_neg_neg, int_mul_zero, int_zero_mul,
    int_mul_one, int_one_mul, int_add_zero, int_zero_add, int_mul_assoc, int_mul_comm,
    int_mul_left_comm, int_add_assoc, int_add_comm, int_add_left_comm]
  try conv => lhs; simp only [← int_neg_add, pullNeg]
  try conv => rhs; simp only [← int_neg_add, pullNeg]
  first | apply balance | apply moveLeft | apply moveRight | skip
  try conv => rhs; simp only [int_add_left_neg, int_add_right_neg]
  try conv => lhs;  simp only [int_add_assoc, int_add_comm, int_add_left_comm, int_add_zero, int_zero_add]
  try conv => rhs;  simp only [int_add_assoc, int_add_comm, int_add_left_comm, int_add_zero, int_zero_add]
  try rfl))

/- Cleared planar rotations. Matrix entries are stored by rows. -/
abbrev V := Int × Int
abbrev Mat := V × V
def N (u v : Int) := u*u + v*v
def M (u v : Int) : Mat := ((u*u-v*v, -(2*u*v)), (2*u*v, u*u-v*v))
def dot (x y : V) := x.1*y.1 + x.2*y.2
def energy (x : V) := dot x x
def add (x y : V) : V := (x.1+y.1, x.2+y.2)
def sub (x y : V) : V := (x.1-y.1, x.2-y.2)
def tr (A : Mat) : Mat := ((A.1.1,A.2.1),(A.1.2,A.2.2))
def act (A : Mat) (x : V) : V := (dot A.1 x, dot A.2 x)
def mm (A B : Mat) : Mat := (act (tr B) A.1, act (tr B) A.2)
def det (A : Mat) := A.1.1*A.2.2 - A.1.2*A.2.1

theorem determinant (u v : Int) : det (M u v) = N u v * N u v := by
  unfold det M N
  poly

theorem gram (u v : Int) :
    mm (tr (M u v)) (M u v) = ((N u v * N u v,0),(0,N u v * N u v)) := by
  unfold mm act dot tr M N
  apply Prod.ext <;> apply Prod.ext <;> poly

theorem composition (u v a b : Int) :
    mm (M u v) (M a b) = M (u*a-v*b) (u*b+v*a) := by
  unfold mm act dot tr M
  apply Prod.ext <;> apply Prod.ext <;> poly

theorem denominator (u v a b : Int) :
    N (u*a-v*b) (u*b+v*a) = N u v * N a b := by
  unfold N
  poly

theorem transpose (u v : Int) : tr (M u v) = M u (-v) := by
  unfold tr M
  apply Prod.ext <;> apply Prod.ext <;> poly

theorem adjoint (A : Mat) (q k : V) : dot q (act A k) = dot (act (tr A) q) k := by
  unfold act tr dot
  poly

theorem inverseScore (u v : Int) (q k : V) :
    dot q (act (M u v) k) = dot (act (M u (-v)) q) k := by
  rw [adjoint, transpose]

theorem addBack (A : Mat) (q k c : V) :
    dot q (act A (sub k c)) + dot (act (tr A) q) c = dot q (act A k) := by
  rw [adjoint, adjoint A q k]
  unfold dot sub
  poly

theorem ropeAddBack (u v : Int) (q k c : V) :
    dot q (act (M u v) (sub k c)) + dot (act (M u (-v)) q) c =
      dot q (act (M u v) k) := by
  rw [← transpose, addBack]

theorem actProduct (A B : Mat) (x : V) : act A (act B x) = act (mm A B) x := by
  unfold mm act tr dot
  apply Prod.ext <;> poly

theorem normPreserved (u v : Int) (x : V) :
    energy (act (M u v) x) = N u v * N u v * energy x := by
  unfold energy
  rw [adjoint, actProduct, gram]
  unfold act dot
  poly

/- Four consecutive quarter turns. Energies below are sums over positions. -/
def J (x : V) : V := (-x.2,x.1)
def sum4 (a b c d : V) := add (add a b) (add c d)
def orbit (a b c d : V) := sum4 a (J b) (J (J c)) (J (J (J d)))
def cycleEnergy (a b c d : V) :=
  energy a + energy (J b) + energy (J (J c)) + energy (J (J (J d)))

theorem annihilation (c : V) : orbit c c c c = (0,0) := by
  unfold orbit sum4 add J
  apply Prod.ext <;> poly

theorem turnEnergy (x : V) : energy (J x) = energy x := by
  unfold energy dot J
  poly

theorem shiftEnergy (c x : V) :
    energy (add c x) = energy c + energy x + 2 * dot c x := by
  unfold energy dot add
  poly

theorem dotSum (q a b c d : V) :
    dot q (sum4 a b c d) = dot q a + dot q b + dot q c + dot q d := by
  unfold dot sum4 add
  poly

theorem gap (c a b e f : V) :
    cycleEnergy (add c a) (add c b) (add c e) (add c f) - cycleEnergy a b e f =
      4 * energy c + 2 * (dot c a + dot c b + dot c e + dot c f) := by
  unfold cycleEnergy
  repeat rw [turnEnergy]
  apply moveLeft
  rw [shiftEnergy, shiftEnergy, shiftEnergy, shiftEnergy]
  poly

theorem energyNonneg (c : V) : 0 ≤ energy c := by
  have h := int_add_le_add (int_mul_self_nonneg c.1) (int_mul_self_nonneg c.2)
  rw [int_add_zero] at h
  exact h

theorem balancedGap (c a b e f : V) (h : sum4 a b e f = (0,0)) :
    cycleEnergy (add c a) (add c b) (add c e) (add c f) - cycleEnergy a b e f =
      4 * energy c ∧ 0 ≤ 4 * energy c := by
  constructor
  · rw [gap, ← dotSum, h]
    change _ + 2 * (c.1 * 0 + c.2 * 0) = _
    rw [int_mul_zero, int_mul_zero, int_add_zero, int_mul_zero, int_add_zero]
  · exact int_le_zero_left_of_nonneg (int_nonneg_mul (Int.NonNeg.mk 4)
      (int_nonneg_of_le_zero_left (energyNonneg c)))

def identity : Mat := ((1,0),(0,1))

theorem idAct (x : V) : act identity x = x := by
  unfold act identity dot
  apply Prod.ext <;> poly

theorem identityCenter (k c : V) :
    act identity (sub k c) = sub (act identity k) (act identity c) := by
  rw [idAct, idAct, idAct]

theorem identityMean (c a b e f : V) (h : sum4 a b e f = (0,0)) :
    sum4 (act identity (add c a)) (act identity (add c b))
      (act identity (add c e)) (act identity (add c f)) = sum4 c c c c := by
  repeat rw [idAct]
  have hh : sum4 (add c a) (add c b) (add c e) (add c f) =
      add (sum4 c c c c) (sum4 a b e f) := by
    unfold sum4 add
    apply Prod.ext <;> poly
  rw [hh, h]
  exact Prod.ext (int_add_zero _) (int_add_zero _)

theorem energyPos (c : V) (h : c ≠ (0,0)) : 0 < energy c := by
  have hn : energy c ≠ 0 := by
    intro he
    have hz := int_sum_nonneg_eq_zero (int_mul_self_nonneg c.1) (int_mul_self_nonneg c.2) he
    exact h (Prod.ext (int_sq_eq_zero hz.1) (int_sq_eq_zero hz.2))
  match energy c, int_nonneg_of_le_zero_left (energyNonneg c), hn with
  | _, Int.NonNeg.mk 0, hn => exact False.elim (hn rfl)
  | _, Int.NonNeg.mk (n+1), _ =>
    change Int.NonNeg (Int.subNatNat (n+1) 1)
    rw [int_subNatNat_succ_succ, int_subNatNat_zero_right]
    exact Int.NonNeg.mk n

theorem staticError (c : V) (h : c ≠ (0,0)) :
    energy (sub (J c) c) = 2 * energy c ∧ 0 < 2 * energy c := by
  constructor
  · unfold energy dot sub J
    poly
  · exact int_mul_pos (by decide) (energyPos c h)

theorem zeroBias (A : Mat) (k : V) (quantise : V → V) :
    add (quantise (act A (sub k (0,0)))) (act A (0,0)) = quantise (act A k) := by
  have hz : act A (0,0) = (0,0) := by
    unfold act dot
    apply Prod.ext <;> poly
  have hk : sub k (0,0) = k := Prod.ext (int_add_zero _) (int_add_zero _)
  rw [hz, hk]
  exact Prod.ext (int_add_zero _) (int_add_zero _)

/- A static correction would require M c = N c. For a non-identity
   rational rotation (v ≠ 0), the squared defect is 4 v² N ‖c‖². -/
theorem similarity (a b : Int) (c : V) :
    energy (a*c.1-b*c.2, b*c.1+a*c.2) = (a*a+b*b)*energy c := by
  unfold energy dot
  poly

theorem staticDefect (u v : Int) (c : V) :
    energy (sub (act (M u v) c) (N u v*c.1,N u v*c.2)) =
      4*(v*v)*N u v*energy c := by
  have h : sub (act (M u v) c) (N u v*c.1,N u v*c.2) =
      (-(2*v*v)*c.1 - 2*u*v*c.2, 2*u*v*c.1 + -(2*v*v)*c.2) := by
    unfold sub act M dot N
    apply Prod.ext
    · poly
      conv => rhs; simp only [pullNeg]
      apply moveRight
      conv => lhs; simp only [int_add_assoc]
    · poly
  rw [h, similarity]
  have e : -(2*v*v)* -(2*v*v) + 2*u*v*(2*u*v) = 4*(v*v)*N u v := by
    unfold N
    poly
  rw [e]

theorem staticObstruction (u v : Int) (c : V) (hv : v ≠ 0) (hc : c ≠ (0,0)) :
    0 < energy (sub (act (M u v) c) (N u v*c.1,N u v*c.2)) := by
  have hp : 0 < N u v := energyPos (u,v) (fun h => hv (congrArg Prod.snd h))
  have hq := energyPos (v,0) (fun h => hv (congrArg Prod.fst h))
  change 0 < v*v + 0 at hq
  rw [int_add_zero] at hq
  rw [staticDefect]
  exact int_mul_pos (int_mul_pos (int_mul_pos (by decide) hq) hp) (energyPos c hc)

/-- Four times the post-centred sum of squares via the second moment. -/
def centred4 (a b e f : V) := 4 * cycleEnergy a b e f - energy (orbit a b e f)

theorem centredGap (c a b e f : V) (h : sum4 a b e f = (0,0)) :
    centred4 (add c a) (add c b) (add c e) (add c f) - 4 * cycleEnergy a b e f =
      4 * (4 * energy c) - energy (orbit a b e f) := by
  have cancel : orbit (add c a) (add c b) (add c e) (add c f) = orbit a b e f := by
    unfold orbit sum4 add J
    apply Prod.ext <;> poly
  unfold centred4
  rw [cancel, ← (balancedGap c a b e f h).1, int_mul_sub]
  exact int_add_right_comm _ _ _

/- A vector of depth n has 2^n integer coordinates.
   At each level the first bit selects the upper or lower half. -/
abbrev Vec : Nat → Type := Nat.rec Int (fun _ V => V × V)
abbrev Index : Nat → Type := Nat.rec Unit (fun _ I => Bool × I)
def dim : Nat → Int := Nat.rec 1 (fun _ d => 2*d)
def zip (op : Int → Int → Int) : (n : Nat) → Vec n → Vec n → Vec n :=
  Nat.rec op (fun _ f x y => (f x.1 y.1, f x.2 y.2))
def plus := zip (· + ·)
def minus := zip (· - ·)
def scale (s : Int) : (n : Nat) → Vec n → Vec n :=
  Nat.rec (fun x => s*x) (fun _ f x => (f x.1, f x.2))
def inner : (n : Nat) → Vec n → Vec n → Int :=
  Nat.rec (fun x y => x*y) (fun _ f x y => f x.1 y.1 + f x.2 y.2)
def H : (n : Nat) → Vec n → Vec n :=
  Nat.rec (fun x => x) (fun n f x =>
    (plus n (f x.1) (f x.2), minus n (f x.1) (f x.2)))

theorem butterfly (n : Nat) (a b c d : Vec n) :
    inner n (plus n a b) (plus n c d) + inner n (minus n a b) (minus n c d) =
      2 * (inner n a c + inner n b d) := by
  induction n with
  | zero =>
    change Int at a b c d
    change (a+b)*(c+d) + (a-b)*(c-d) = 2 * (a*c+b*d)
    poly
  | succ n ih =>
    have merge (i j k l r s t u : Int)
        (h : i+k = 2*(r+t)) (g : j+l = 2*(s+u)) :
        (i+j)+(k+l) = 2*((r+s)+(t+u)) := by
      rw [show i+j+(k+l) = (i+k)+(j+l) by poly, h, g]
      poly
    exact merge _ _ _ _ _ _ _ _ (ih a.1 b.1 c.1 d.1) (ih a.2 b.2 c.2 d.2)

theorem orthogonal (n : Nat) (x y : Vec n) :
    inner n (H n x) (H n y) = dim n * inner n x y := by
  induction n with
  | zero => exact (int_one_mul _).symm
  | succ n ih =>
    change inner n (plus n (H n x.1) (H n x.2)) (plus n (H n y.1) (H n y.2)) +
      inner n (minus n (H n x.1) (H n x.2)) (minus n (H n y.1) (H n y.2)) =
      2 * dim n * (inner n x.1 y.1 + inner n x.2 y.2)
    rw [butterfly, ih, ih, ← int_left_distrib, int_mul_assoc]

theorem parseval (n : Nat) (x : Vec n) :
    inner n (H n x) (H n x) = dim n * inner n x x := orthogonal n x x

theorem interchange (op g : Int → Int → Int)
    (law : ∀ a b c d, op (g a b) (g c d) = g (op a c) (op b d))
    (n : Nat) (a b c d : Vec n) :
    zip op n (zip g n a b) (zip g n c d) = zip g n (zip op n a c) (zip op n b d) := by
  induction n with
  | zero => exact law a b c d
  | succ n ih => exact Prod.ext (ih a.1 b.1 c.1 d.1) (ih a.2 b.2 c.2 d.2)

theorem linear (op : Int → Int → Int)
    (p : ∀ a b c d, (op a b) + (op c d) = op (a+c) (b+d))
    (m : ∀ a b c d, (op a b) - (op c d) = op (a-c) (b-d))
    (n : Nat) (x y : Vec n) : H n (zip op n x y) = zip op n (H n x) (H n y) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have step (g : Int → Int → Int)
        (hg : ∀ a b c d, g (op a b) (op c d) = op (g a c) (g b d)) :
        zip g n (H n (zip op n x.1 y.1)) (H n (zip op n x.2 y.2)) =
        zip op n (zip g n (H n x.1) (H n x.2)) (zip g n (H n y.1) (H n y.2)) := by
      rw [ih, ih, interchange g op hg]
    exact Prod.ext (step (· + ·) p) (step (· - ·) m)

theorem pairTwice (n : Nat) (s : Int) (x y : Vec n) :
    plus n (plus n (scale s n x) (scale s n y)) (minus n (scale s n x) (scale s n y)) =
      scale (2*s) n x ∧
    minus n (plus n (scale s n x) (scale s n y)) (minus n (scale s n x) (scale s n y)) =
      scale (2*s) n y := by
  induction n with
  | zero =>
    change Int at x y
    change s*x+s*y+(s*x-s*y) = 2*s*x ∧ s*x+s*y-(s*x-s*y) = 2*s*y
    constructor <;> poly
  | succ n ih =>
    exact ⟨Prod.ext (ih x.1 y.1).1 (ih x.2 y.2).1, Prod.ext (ih x.1 y.1).2 (ih x.2 y.2).2⟩

theorem congrPair {α : Type} (f : α → α → α) {a b c d : α} (h : a=b) (g : c=d) :
    f a c = f b d := by rw [h,g]

theorem twice (n : Nat) (x : Vec n) : H n (H n x) = scale (dim n) n x := by
  induction n with
  | zero => exact (int_one_mul _).symm
  | succ n ih =>
    have hp := linear (· + ·) (by intros; poly) (by intros; poly) n (H n x.1) (H n x.2)
    have hm := linear (· - ·) (by intros; poly) (by intros; poly) n (H n x.1) (H n x.2)
    rw [ih, ih] at hp hm
    have h := pairTwice n (dim n) x.1 x.2
    exact Prod.ext ((congrPair (plus n) hp hm).trans h.1)
      ((congrPair (minus n) hp hm).trans h.2)

/- Independent cleared matrices in each two-coordinate band. -/
abbrev Bands : Nat → Type := Nat.rec Mat (fun _ B => B × B)
def rotate (t : Mat → Mat) : (n : Nat) → Bands n → Vec (n+1) → Vec (n+1) :=
  Nat.rec (fun A x => act (t A) x) (fun _ f A x => (f A.1 x.1, f A.2 x.2))

theorem bandScore (n : Nat) (A : Bands n) (q k c : Vec (n+1)) :
    inner (n+1) q (rotate id n A (minus (n+1) k c)) +
    inner (n+1) (rotate tr n A q) c = inner (n+1) q (rotate id n A k) := by
  induction n with
  | zero => exact addBack A q k c
  | succ n ih =>
    have merge (a b c d e f : Int) (h : a+b = c) (g : d+e = f) :
        (a+d)+(b+e) = c+f := by
      rw [← h, ← g]
      poly
    exact merge _ _ _ _ _ _ (ih A.1 q.1 k.1 c.1) (ih A.2 q.2 k.2 c.2)

theorem fused (n : Nat) (A : Bands n) (q k c : Vec (n+1)) :
    inner (n+1) (H (n+1) q) (H (n+1) (rotate id n A (minus (n+1) k c))) +
    dim (n+1) * inner (n+1) (rotate tr n A q) c =
    dim (n+1) * inner (n+1) q (rotate id n A k) := by
  rw [orthogonal, ← int_left_distrib, bandScore]

/- Sparse and flat inputs. The sign statement also holds at amplitude zero. -/
def entry : (n : Nat) → Vec n → Index n → Int :=
  Nat.rec (fun x _ => x) (fun _ f x j => f (if j.1 then x.2 else x.1) j.2)
def spike : (n : Nat) → Index n → Int → Vec n :=
  Nat.rec (fun _ s => s) (fun _ f i s =>
    (f i.2 (if i.1 then 0 else s), f i.2 (if i.1 then s else 0)))
def first : (n : Nat) → Index n := Nat.rec () (fun _ i => (false,i))
def flat : (n : Nat) → Int → Vec n := Nat.rec id (fun _ f s => (f s, f s))

theorem entryZip (op : Int → Int → Int) (n : Nat) (a b : Vec n) (j : Index n) :
    entry n (zip op n a b) j = op (entry n a j) (entry n b j) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases j with
    | mk bit j =>
      cases bit
      · exact ih a.1 b.1 j
      · exact ih a.2 b.2 j

theorem spikeSign (n : Nat) (i j : Index n) (s : Int) :
    entry n (H n (spike n i s)) j = s ∨ entry n (H n (spike n i s)) j = -s := by
  induction n generalizing s with
  | zero => exact Or.inl rfl
  | succ n ih =>
    cases i with
    | mk b i =>
      cases j with
      | mk t j =>
        have step (op : Int → Int → Int) (x y : Int)
            (law : ∀ a b : Int, (a=x ∨ a= -x) → (b=y ∨ b= -y) →
              op a b = s ∨ op a b = -s) :
            entry n (zip op n (H n (spike n i x)) (H n (spike n i y))) j = s ∨
            entry n (zip op n (H n (spike n i x)) (H n (spike n i y))) j = -s := by
          rw [entryZip]
          exact law _ _ (ih i j x) (ih i j y)
        cases b <;> cases t
        · exact step (· + ·) s 0 (fun a b ha hb => by
            rw [show b = 0 from hb.elim id (fun h => h), int_add_zero]; exact ha)
        · exact step (· - ·) s 0 (fun a b ha hb => by
            rw [show b = 0 from hb.elim id (fun h => h), int_sub_def, show -(0:Int) = 0 by rfl, int_add_zero]; exact ha)
        · exact step (· + ·) 0 s (fun a b ha hb => by
            rw [show a = 0 from ha.elim id (fun h => h), int_zero_add]; exact hb)
        · exact step (· - ·) 0 s (fun a b ha hb => by
            rw [show a = 0 from ha.elim id (fun h => h), int_sub_def, int_zero_add]
            exact hb.elim (fun h => Or.inr (congrArg Neg.neg h))
              (fun h => Or.inl ((congrArg Neg.neg h).trans (int_neg_neg s))))

theorem spikeMagnitude (n : Nat) (i j : Index n) (s : Int) :
    (entry n (H n (spike n i s)) j).natAbs = s.natAbs := by
  cases spikeSign n i j s with
  | inl h => rw [h]
  | inr h => rw [h, Int.natAbs_neg]

theorem spikeEnergy (n : Nat) (i : Index n) (s : Int) :
    inner n (spike n i s) (spike n i s) = s*s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases i with
    | mk b i =>
      cases b
      · exact (congrPair (· + ·) (ih i s) (ih i 0)).trans (int_add_zero _)
      · exact (congrPair (· + ·) (ih i 0) (ih i s)).trans (int_zero_add _)

theorem scaleSpike (n : Nat) (i : Index n) (r s : Int) :
    scale r n (spike n i s) = spike n i (r*s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases i with
    | mk b i =>
      have h := ih i 0
      rw [int_mul_zero] at h
      cases b
      · exact Prod.ext (ih i s) h
      · exact Prod.ext h (ih i s)

theorem byEntry (n : Nat) (x y : Vec n) (h : ∀ j, entry n x j = entry n y j) : x=y := by
  induction n with
  | zero => exact h ()
  | succ n ih =>
    exact Prod.ext (ih x.1 y.1 (fun j => h (false,j)))
      (ih x.2 y.2 (fun j => h (true,j)))

theorem firstFlat (n : Nat) (s : Int) : H n (spike n (first n) s) = flat n s := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have step (op : Int → Int → Int) (ho : ∀ a, op a 0 = a) :
        zip op n (H n (spike n (first n) s)) (H n (spike n (first n) 0)) = flat n s := by
      apply byEntry
      intro j
      have hz : entry n (H n (spike n (first n) 0)) j = 0 :=
        (spikeSign n (first n) j 0).elim id (fun h => h)
      rw [entryZip, hz, ho, ih]
    exact Prod.ext (step (· + ·) int_add_zero) (step (· - ·) int_add_zero)

theorem flatAdversary (n : Nat) (s : Int) : H n (flat n s) = spike n (first n) (dim n*s) := by
  rw [← firstFlat, twice, scaleSpike]

def sqAt (n : Nat) (x : Vec n) (i : Index n) : Int := entry n x i * entry n x i

/-- A maximising coordinate and the cleared squared peak-to-RMS ratio. -/
def Ratio (n : Nat) (x : Vec n) (r : Int) : Prop :=
  0 < inner n x x ∧ ∃ i, (∀ j, sqAt n x j ≤ sqAt n x i) ∧
    dim n * sqAt n x i = r * inner n x x

theorem spikeAt (n : Nat) (i : Index n) (s : Int) :
    entry n (spike n i s) i = s ∧ ∀ j, entry n (spike n i s) j = s ∨
      entry n (spike n i s) j = 0 := by
  induction n generalizing s with
  | zero => exact ⟨rfl, fun _ => Or.inl rfl⟩
  | succ n ih =>
    cases i with
    | mk b i =>
      have z (j : Index n) : entry n (spike n i 0) j = 0 :=
        ((ih i 0).2 j).elim id id
      constructor
      · cases b <;> exact (ih i s).1
      · intro j
        cases j with
        | mk t j =>
          cases b <;> cases t
          · exact (ih i s).2 j
          · exact Or.inr (z j)
          · exact Or.inr (z j)
          · exact (ih i s).2 j

theorem spikeRatio (n : Nat) (i : Index n) (s : Int) (hs : 0 < s*s) :
    Ratio n (spike n i s) (dim n) := by
  refine ⟨(spikeEnergy n i s).symm ▸ hs, i, ?_, ?_⟩
  · intro j
    unfold sqAt
    rw [(spikeAt n i s).1]
    cases (spikeAt n i s).2 j with
    | inl h => rw [h]; exact int_le_refl _
    | inr h => rw [h]; exact int_mul_self_nonneg _
  · unfold sqAt
    rw [(spikeAt n i s).1, spikeEnergy]

theorem dimPos (n : Nat) : 0 < dim n := by
  induction n with
  | zero => exact (show (0:Int) < 1 by decide)
  | succ n ih => exact int_mul_pos (show (0:Int) < 2 by decide) ih

theorem collapse (n : Nat) (i : Index n) (s : Int) (hs : 0 < s*s) :
    Ratio n (spike n i s) (dim n) ∧ Ratio n (H n (spike n i s)) 1 := by
  have h (j : Index n) : sqAt n (H n (spike n i s)) j = s*s := by
    unfold sqAt
    cases spikeSign n i j s with
    | inl e => rw [e]
    | inr e => rw [e, int_neg_mul, int_mul_neg, int_neg_neg]
  refine ⟨spikeRatio n i s hs, ?_, i, ?_, ?_⟩
  · rw [parseval, spikeEnergy]
    exact int_mul_pos (dimPos n) hs
  · intro j
    rw [h, h]
    exact int_le_refl _
  · rw [h, parseval, spikeEnergy, int_one_mul]

theorem reversal (n : Nat) (s : Int) (hs : 0 < s*s) :
    Ratio n (flat n s) 1 ∧ Ratio n (H n (flat n s)) (dim n) := by
  constructor
  · rw [← firstFlat]
    exact (collapse n (first n) s hs).2
  · rw [flatAdversary]
    apply spikeRatio
    rw [int_sq_mul]
    exact int_mul_pos (int_mul_pos (dimPos n) (dimPos n)) hs

/- Each row uses a common denominator for all five MSEs. Arguments follow
   the verifier's order. The final pair is the reduced post/pre ratio. -/
abbrev row (den raw post pre postH preH num div : Nat) : Prop :=
  0 < den ∧ 0 < pre ∧ 0 < div ∧ post * div = pre * num ∧
  2 * pre ≤ post ∧ preH < raw ∧ preH < post ∧ preH < pre ∧ preH < postH

theorem key_aggregate_over_8_configs :
    row 213448916287725630898567669942604407375233781511866561873066259357079595025443240598595140415115018910174404731795305357395639642278661142007559086124802563208264936792192726954593879536018406022558450728796531594629489065463110236966818501726283099133881827520073799050969894044189193977210692878736482802109126542676914346022123674058287080442655394328740040379022237193947059965350506834434990027522845248224825299358834510588395470183833319789730225646237549878075099248309936119013816943846415282948503806240002123536101123985297320201206374183334290068384898182568512641286496319514783287630944325920682783457118255661273232897625265927063197024006468982548767598927952349185943603515625000000000000000000000000000000
      37423795605064277653282789233695396480314873774423968500138135860196053676899498398222669136424749348745716897599719322486001146160761168290227780298632861696109998382975910910789831120646328043077690406806044881325493077653094804043886939798826938702668421781702604630071912336609925623087011816137637407676319951723278684004460621327674109947694984310377650328861797712894231197991301320670787746023516122726865840675615846535811459099215866871617915806271037763331349493499127323836234710848592188786899608316186155378892030980053976437728060568893148806057862599373232274529401893502494288672052554956836351822879609825155820293521217461937671740560815929925287962849121376793692906177205929761311905071250000000000000
      37905596348404114265196234636256595756724241056089205937531058788561298192130482197536267502214639301977052492774474507425288198921598505345273942801720935938486849708336102513184192865539627796415159236359783813011431435249843679476752681252022129653726208911997720629301529267796318704963591503015231811907230480793173314328773324007895238692352893170204907252441390354129832434083241390943109877103521978528427283165204405728834857917867813637343627517510796339055803049275854880720916202804003717151404440312740713661861485743512819100761579854515085385144933121994592377199280436113866491383222498425795044450678119129000303371126890454810824541443897280806578300045628785762095676206005300042210474238250455034061976
      13220981049234849857908490019301240722319965994866552453847872538221280830497183695462127411703448537516815875339456993189194426493744061789041354147994704502420153255880151282880372195418455202877684586546217368917265039122401336480064981890455639632150229511150681214469043744608274432194887351233147694519377938788938338746213307931554380335259950521693976270018490040849302934328165095386540199973181095539980102134120635987812155313631353775333471776944426657123040650830010348610172073158170414783587717568508128795811176769476508681893464789692978422067309187445416331159936985892473431760007104602635018435576938332428004633520882791132086298318173187498577063667500240330809901934117078781127929687500000000000000
      35281924389607305599985251186691964898535885038007901467005990393317931330276417783162350193676805534179770540180882740500056593080966413727267336262432406211987608724811013807569119559447032562146385749418258325994751293047401576906579263515562435890253795233833247274969673473792289357914855192640606314597697090586824043071916842853027531180975669516212452376251435888164780749183909935099040504908901217460953223964021608688642628228916171099869503046303821272906786606624426719779228739631305197267155869382248830815672418636394156441019749935875330127294328116257892436994746970727825251542224276432889133759142480338789405330931587350406714950318071898434936723238257264035557002336531904803230253280795171148669071
      5547995233151807928155590388332650806082154706020609336126188807083647250316405425513727234416025404144950496178510695724109971082388985261497650486317322239757617799189308220760261813916899950729184743185534367970041427345038146282144350205624418584755293278204693604709518872235790883110137371595281401079962400591332552355901161331403819916543778215621012363013790372906143459423408614650821189846683611393194809142397812726623854306404632766258118116172783317499393683758721225553078310989961563415742384122997455263742173415904387562328251045534482364625881438601392363664952860383009651608821980492267771885799016045964238096295592226397327299768663067050933348383130952560590775718585598631561264615094055660233472
      4738199543550514283149529329532074469590530132011150742191382348570162274016310274692033437776829912747131561596809313428161024865199813168159242850215116992310856213542012814148024108192453474551894904544972976626428929406230459934594085156502766206715776113999715078662691158474539838120448937876903976488403810099146664291096665500986904836544111646275613406555173794266229054260405173867888734637940247316053410395650550716104357239733476704667953439688849542381975381159481860090114525350500464643925555039092589207732685717939102387595197481814385673143116640249324047149910054514233311422902812303224380556334764891125037921390861306851353067680487160100822287505703598220261959525750662505276309279781306879257747
      1652622631154356232238561252412655090289995749358319056730984067277660103812147961932765926462931067189601984417432124148649303311718007723630169268499338062802519156985018910360046524427306900359710573318277171114658129890300167060008122736306954954018778688893835151808630468076034304024360918904143461814922242348617292343276663491444297541907493815211747033752311255106162866791020636923317524996647636942497512766765079498476519414203919221916683972118053332140380081353751293576271509144771301847948464696063516099476397096184563585236683098711622302758413648430677041394992123236559178970000888075329377304447117291553500579190110348891510787289771648437322132958437530041351237741764634847640991210937500000000000 := by decide

theorem logit_aggregate_over_8_configs :
    row 27321461284828880755016661752653364144029924033518919919752481197706188163256734796620177973134722420502323805669799085746641874211668626176967563023974728090657911909400669050188016580610355970887481693285956044112574600379278110331752768220964236689136873922569446278524146437656216829082968688478269798669968197462645036290831830279460746296659890474078725168514846360825223675564864874807678723522924191772777638317930817355314620183530664933085468882718406384393612703783671823233768568812341156217408487198720271812620943870118056985754415895466789128753266967368769618084671528897892260816760873717847396282511136724642973810896034038664089219072828029766242252662777900695800781250000000000000000000000000000000000000
      16788571554152926463910876965737339680457404324205161724687846816633877273722081885085604576059970184459663920549946072999292558130369085751073639053886691054124095515995611951899578645952482060405403957271741972986653761791093000634011322851086810132780132098554308906939170151725473094324949981015637609420676754522583995897264000076197502714185490974024480572216066105841779657570664128960659506472422960163754875802678258049414367326254111721420814207107697457038263907429266286466644520727708751276834364399081029587312813241017568582756756182750742991809684679174525207732593624145448128508258797616786578802040223995296731827607416293880941983471327843249930051205855456029562526692073191294225727170340992091793850368
      14596293627314992807503929983498406866478626552848850086275430594480687072766190166928308677501971522221975038956019468386257789359811991923667366259320892259368600769340090305048145144629218463609221670271503517313379725794020005199346735411406849444274906810948252227652548543889733122626543914116004868462618981601947968110747483575306352478216940055120673808793315994000444946719847884687073189050901090133967855968156081188732447636589722613259028428612645387862464053593944647769158156634038545811673386479047573180063373633949602004973019032881730911818352316546506673640306494088813374679213539866210900032426113366109955047548082288365436557562296898724972991977347846380991576830121137145165765383923797041260471424
      5314324382670351768315457440873433647017374595388851389803755166823327481347708431509115191817682477993952785282101074269592365947394102605744077291308954231445107485387789435303845832941019001676743445984298700985817733363550781456119486598674421282187441107327152168602759315498737153530126229144667566649116782043009962173661165986247965173069858886983699144155831914771852338199037502756018518669904710393670377433653939689939429226201755580160829223983661956170102841423091408168896303430598973352450007401744734198163901464078075561800316788036311225736052745027502146043937592678456910956724146036412925801480895166939936269787383518719331641056579182345222357418459104280140739523916938986909496391718899797077000192
      13691871669120783035212231509698020818513660562424633884005217426385118186805780031146902012911829661500732914300933050925589762293690983575323010293925259554820386073295453240203765950944999998371803928195499144285722400028112927737052921505648879583990553171027971142301833488158648503248270014881840087958521897350973887587318598810009840837757861617018136575505273279787875855003287516900960340559064263237405391472631727036829934782452876672822575447004039124834955405576727804972050882066845870856624183598343462898688705897164870880393487569020855482743381689361562108002624646269083894010591272226033370765861530579084365877398825196387681217043530393143320419174720316371821237445375722420665407587299535815397424869
      2190157127553090812110669290824129427366839230910663342248328063484328205547947722710077599883250717395817170194835918524675179541769104253134146362538106287417354679562718908950815049160397771784393248125836696132412451449778448370514523030275262617852125137300469108491978645399132565147946718655748239770417347644881558080795862208994634366805466481643197027011196426285339267482305643445034969046651100454365738552580213570707558845644627567250563839161533513250207437019236812334636053662918525775246560111225963416194597093688276247616806674222701362084563559083295155569052351249180321582404429891406769572328133592900715462883980121359327211810651420877942848944038079496614672991659252299441173990652453553138076928
      114033543963398381308624452996081303644364269944131641299026801519380367755985860679127411542984152517359179991843902096767638979373531186903651298900944470776317193510469455508188633942415769246947044298996121229010779107765781290619896370401616011283397709460533220528535535499138540020519874329031288034864210793765218500865214715432080878736069844180630264131197781203128476146248811599117759289460164766671623874751219384286972247160857207916086159598536292092675500418702692560696548098703426139153698331867559165469245106515231265663851711194388522748580877473019583387814894485068854489681355780204772656503329010672734023808969392877854973105955444521288851499823030049851496693985321383946607542061904664384847433
      41518159239612123189964511256823700367323239026475401482841837240807245948028972121164962436075644359327756135016414642731190358964016426607375603838351204933164902229592104963311295569851710950599558171752333601451701041902740480125933489052143916267089383650993376317209057152333884011954111165192715364446224859711015329481727859267562227914608272554560149563717436834155096392179980490281394677108630549950549823700421403827651790829701215470006478312372359032578928448617901626319502370551554479316015682826130735923155480188109965326564974906533681451062912070527360515968262442800444616849407390909475982824069493491718252107713933739994778445754524862072049667331711752188599527530601085835230440560303904664664064 := by decide

theorem key_d16_T16_b3 :
    row 4200414529879157637593170001960122712008367130537290841480671902185595816806008487388304322447036970601908552596045027721947123172198102973230945168956978361691750612484756944796948245180486872848097641952966310873491145390540560884145443134403990870390165872863160525381649455714251325047503549114935594843700528144836425781250000000000000000000000000
      1410992471774893980906413441456702248880026147309750339538242997132365049083011302189305244762336662472156761682121545611796895309937089383728162466292717037675578328482623222002429725977109107102282826937922264693902892402236872235568467260914918542311123720441262480575720935533565554449287314673012557433234447150342359319740177577918443053600000000
      1400427461902833651107544245776899957677485757699081394003661803056557770416324841956255667323482208273334143850902337655594273959344472415683162073301370035837668140309813101562627954527760889182001977725288452526614234334830481369109644931413110119731036672809403197426434581927483131589577299141146528464772406103533647387126269562326994527235972240
      424527744326647997322529228599440681120962932740341690586545484058317476398914935673013643625305444307077905381958467664943606292593331433649711117012914025647341915153826176396566097266603696108033147840431885778653707765431601425466649557211015973857524524891304121664162429797366052861151737686203975435716984065948054194450378417968750000000000000
      1348668106065335730598366002554280063907574233378686711501462461761422370741119692237689832059425984503993957041480508019138247563229179106037816378657280908472280798307421539140076031662654665762628162664796963179889020092507542272766344492232518598507779315706273486532980050433917288165800139018833261864732176346091924471791965554386451786456278973
      164009068158845323543962310435080882471406802605291864676801324846725996449929456682700688422039339499962981704377057703248201703831191544001132939435251873657223206007560115540098488632934341048228320489180754616856196610632897366112342099262541910702971257438205527886851710227549554001032835770413553311014002397774683582726276485487918109691495424
      17505343273785420638844303072211249470968571971238517425045772538206972130204060524453195841543527603416676798136279220694928424491805905196039525916267125447970851753872663769532849431597011114775024721566105656582677929185381017113870561642663876496637958410117539967830432274093539144869716239264331605809655076294170592339078369529087431590449653
      5306596804083099966531615357493008514012036659254271132331818550728968454986436695912670545316318053838473817274480845811795078657416642920621388962661425320591773939422827204957076215832546201350414348005398572233171347067895017818333119465137699673219056561141301520802030372467075660764396721077549692946462300824350677430629730224609375000000000 := by decide

theorem logit_d16_T16_b3 :
    row 537653059824532177611925760250895707137070992708773227709526003479756264551169086385702953273220732237044294732293763548409231766041357180573560981626493230296544078398048888934009375383102319724556498169979687791806866609989191793170616721203710831409941231726484547248851130331424169606080454286711756139993667602539062500000000000000000000000000000000
      781026561412211956092698556393235017051807765396443245293822576554319330141308203653793858504724185554121297191747838382982004892161036422247058801542071684250296630937113509122812385767872276326996084796854138788937855641000557855287981598082555559482946052678543454017499347615332692836748093233244461999736493505537222373514355387500127607461177458688
      642870269573449360596580440190648753382786860151137254898723006381415499277625299575478618982560555007197184445269025586646147524227223838957989918794704222549038496126631165229625101395544438061708732738348841295216284667305972177608009155524318004625294335797772502936495722826833242200247672334815193273844666152417801176059070070576703050424176226688
      199250213076592215765938328356090958704327483413936853964934189554629186495157972355924744561460100192279558769749501973387184057856650333814791095475693554322240254841930059883951568497698671058144475236245856596170490731054263781279092353452391216639658941109814858539552504123496202788879963122300281757129851538775645052997910789947486482260735623168
      546308883236560654548645545938837247655833860026268125172683699923911634082515604212626983676306815501546749227114159037360969710442121420710665258588776391704488556288893534923964346330779331560921003277797534197070636419445661064451256840080239077773425593832116764428784681197652754565346571388770487606237334770553603825704872182132078807224415758667
      82567423103371214597424407035457496788762832201528536423366536253331994986501281271466314275994379156983273672120757374896259092145802801352657784439632900005944603261454044927350821352106958580617058615628735765973746509459762222830685021496212661150775947597327868950181941314284953222053332226084242142474226132129358184898395928454567813022602135552
      5022423981042573129660784688989443385803022344930759803896273487354808588106447652933426710801254335993728003478664262395673027533025186241859296240583626738664363250989305978356446104652690922357099474518350322618877223963327907637562571527533734411135111998420097679191372834584634704689434940115743697451911454315764071687961484926380492581438876771
      1556642289660876685671393190281960614877558464171381671601048355895540519493421659030662066886407032752184052888667984167087375452005080732928055433403855893142501990952578592843371628888270867641753712783170754657581958836361435791242909011346806379997335477420428582340253938464814084288124711892970951227576965146684726976546178046464738142661997056 := by decide

theorem key_d16_T16_b4 :
    row 45737847103128605387125628910232447308535553199183833607233982934909821116332092418228202622201069235443004239379156968527868674541712676819625847395309319938421284447056242287788992003076412615457063212376744273955792472030330551849583714130176789477581806171176636831933516295555181094961705312584854254964739084243774414062500000000000000000000000000
      2836943795112106533043554871587133669333743689023123634356037317492146600330892531245128814584518043065557464544565058307384142044676459690528221433547296407192393819334278820323705467331941746671959786550927582905078946897004688114479713695823351621197682840832539152991497460633897807636408605843276880531169713789636152866911920948383405083200000000
      3266129554475103863184610979116648207798568030492473781622543100209302368808896874590195409927380459786122258494261407525319391034220342462538217561045322274642629551053217117200683666799284829968262262497834710621945144514743121564403694752290833356229304403829510303865372488930262726595193927748009062715065974930623066449042288736452158170417751456
      1098661442148212939798078559106358507562962723459028092539984536370401795772204710167565264642153691070136816560968006258276261810756829619859950441284883921384766303793901054668964916176898024466422562542463987860614516801723852921483148078994078652410980775939331300674829330649094222614115908006587418967114899714943021535873413085937500000000000000
      2521022170920566161617417801187375343758480898656363015318617355845330053016275014544932854303771555138882194534438674294571489932980763317948057544685612579066588408483328689181227970311142232005774070969860218080624780065446975898692170189727649286944229808709650909313714023070923256771262255721361908445823310988641425073997275341970933441759374155
      299960643410310002469253948588619050217019120116704990302639817083121831318282594233334590313527855230492986370174544329881301019428720546315117518755890942019790796987608223394775680909298824018921048623570681636014568160642933570983116694899975536568213276956470064444524159099404749653972932644831264577841026426950644382151225306299881652100186368
      102066548577346995724519093097395256493705250952889805675704471881540699025278027330943606560230639368316320577945668985166230969819385701954319298782666321082582173470413034912521364587477650936508195703057334706935785766085722548887615461009088542382165762619672196995792890279070710206099810242125283209845811716581970826532571523014129942825554733
      34333170067131654368689954972073703361342585108094627891874516761575056117881397192736414520067302845941775517530250195571133181586150925620623451290152622543273946993559407958405153630528063264575705079451999620644203650053870403796348377468564957887843149248104103146088416582784194456691122125205856842722340616091969422996044158935546875000000000 := by decide

theorem logit_d16_T16_b4 :
    row 5854444429200461489552080500509753255492550809495530701725949815668457102890507829533209935641736862136704542640532091971567190341339222632912108466599592952117924409223199012836990976393780814778504091184223267066341436419882310636746715408662629053130471189910609514487490085831063180155098280010861344635486602783203125000000000000000000000000000000000
      1573811281233187854946933148513486386097679948170918799801607073272891565809647835537048386288681331467281013485381811606136649845282182386447195583274204827321168304176981996075839264483938741785779017649634708632494124025232318330141494926265103093893120892020586581919008197061300957673447229703581280475721223113952784904862617873407850240783132327936
      1571258219425005020220728612414609647786130006522550247735309070495531525429379473863300245767554771279710568213215861472199879500577252568524553461929343392974899593127600093163635960840197399946293148938767829928532766434424015183432139234082731157544377343734587735063921158554306733464620144353825657359544774209082709681371044801599001911179782823424
      571088604195334081577490871196104043576235277678056518696296037806922777060793613866876270728764410046526048419605807418410878827251688457597504441083744825028481418693865824679229160051119039607445740639932259965771309390541593209306431847017453863844326420729085132225883319362248969503275817173149379033460111491638592641623714853820547251283565674496
      1714088995752518892770834661209234572109386656554827406767632653387134067171604409836312326182641500289967214115591047899357071066821755254297249693009659209042762657746704071215358600967525933311176274804051623814855084062457293658073616931974219821399967286456694199585697064326091062430534060865676484763283827350404228253709123853902074099634327935223
      144525604689932707797621992434550758665005490112050318826398281721374039103937329675874349078442889576388311428560549912463390179910272693933686666609409393353086384912737880001280816415962113830003393167978749200585590926735404876360863033199354740302110995074060641918031389071156682242589383724110744782406320806214219971487549882280171401512192691968
      3068863709814462930118610571122284468332285168989355952608025528311585010604256784889258292514755412655684703541437229437890389649564946422899518480330748814404100767827343931960226486016010546770103806521030917829165559442234404655140896941567834292078861999481616670046721012801380338798086219441065737030360887127114667346427821878123050607773013327
      1115407430069011878081036857804890710109834526714954138078703198841646048946862527083742716267117988372121188319542592614083747709475954018745125861491689111383752770886456688826619453224841874233292462187367695245647088653401549236926624701205964577820950040486494398878678358129392518561085580416307380924726780257106626253171318073868256350163214208 := by decide

theorem key_d16_T32_b3 :
    row 544512541550320486986142015159705120855188218142516739472107804482345905677151123976008011263048517627995930438253329993356223577241482505121324199297965722470063614265797772843351733510251035771832782471419723455687472105773240400425557402362967089627249560000188262885127280724972433615333400200858374495176343221114577413321744066475222143986365801859030715252607747943742499911608435802130076600823584816900064539180700282113253750468962550484005677668973341525701783796709020711769941183281671640174754607755107458000257969350248265819404015773811964460165556588184981227771674284476487978650368178369088733308975141993043961473533841650671420979608339241195835711550898849964141845703125000000000000000000000000000
      181254753787425941480046906329120190095271056462773120647802971487252881082970764581696171490356896034868756542959025544891404199176875498421364350087374063173105353414381228179667405196383621059202737837077228598205457557771820353658131969045531202570670194870089266234080990381105479351054724535270100417621713346083846645243580648003927069350124644729112449686839195957899352882888761454977666365308831454619266833530681487807651077305308580531196087731049830704216709251190553000965172267396435573991406476553151149653360428483488368095013990712628551116571786849924096472008109640214810751439356537535082386184633702756045726229163332879242769868140460954233238316979397218753690286593537594525631508125000000000000
      176224472544522636310176918781918947168697987867020412321615633422431293053562405603373697088648883676189744411696286940813984462338093182095850368612160895706825957969876329407262382055275817879405528546237149161001191722293365508116095428501331034182650862199842513395619243561317044785687374805254793914626089256310887371960154251339190223216048735627435195436334274756998228277198922473116237779825167826293764721949374235443087748931456518469437115691168093203887823432179928947526760714463071366795325066992986166746090372614882680572630428326989185594700076846328121351711059026829114411409069534796184128878398814321141865115174824767001115939524344273217839264264267226841954440832840615649217808395095833954512
      60459753813442195247895871938631100187911600291688546640960996854671770668537491239414635053637323179861018054267626940968199711661109160415994396953721485128717155633761807417158720651889915156546868817949586905783840033742074863730710912680243250829014713965317154511247722734958311192847281534671223959916653602186254628818912917966153677097315812048699150929505575831303908792875676943371754761065935003533233831958337205953704601552744369696792325066893520869992223290993713765914438744451718956542074426463659310870629312007797000946045282222768674054861917453316131412368500827896446433095182404591535352512955620645747573382580854858912287415091812613953346194266563043129281140863895416259765625000000000000000
      165422909496966024130921533591021847486730525051064778338401626716517784235039762472806425863802882969374895760986093132309325882651538891432633738191770962706362752125736629586923927157537780718088687974972294830740131404009290858636541818636465500456111969471670481392392035974894682409026696431916994136681681589679269194459875528903326939994991331409125872711258558321289267863361433055964931518478918778948468856182526211674484025777071725628058130876610918854990673013484888793353027813001786384164362213966956841215162937629032448494142156462002200786108826685165069021850803092402629688601805437485619452223776277379753958087150371170752525455864082407667356815742700778960391506299658755389129894549438809590415
      21740106321872347908047053615694211813145406034708648753767852275342632714020036795391294418230668765723991856034071767602473685622422516563463388121278227660820182210848366934011203486235358737290132345097586191576354095234876365605917128198559867538669085279715698046552815067367800016121313586988518794916815379137316685656398140988729385450170139459325563166110904925914937945760400031151959793501435675544167015932030990083991207356366902259471810800321507254775278555764266582959470509090850516220373973827809754533717294470789462838214103972490175024459739995394247186523985372877626798901134171057157955225101854166461090315864048798677781727809760708108377931954328536474285450924235954694003416091901233363200
      150877116904557051635425444162601838329364715639572270823301056012355559121200689728915836548500756572080260626452300463025671628714120875082063671756987068242145511960510555999368477787051213937847199097805778391268143597853908825441862524401824515567338066951919960098989078391538565741170697607238693420056583267389458366404241653543827245904151314749516434448916331127566976264725104857120066592316068344429593083860765612536890196002959348004655064804082271578671081705633500811238664995259478909927504338178926512625077373814111884051909613293655124652996641135554898417560838207901639050863929396229609699382190765685909131091759267779966708852332486535289245945431735639419481541808938883261316616776623145509
      51763487853974482232787561591293750160883219427815536507672086348177885846350591814567324532223735599196077101256529915212499753134511267479447257665857435897874277083700177583183836174563283524440812344134920296047808248066844917577663452637194564065937255107292084341821680423765677391136371176944541061572477399132067319194274758532665819432633400726625985384850664239130058898009997383023762637898916955079823486265699662631596405438993467206157812557271850059924848708042563155748663308605923764162734954164091875745401808225853596700381234779767700389436573162085728948945634270459286329704779455985903555233694880689852374471387718201123533745797784772220330645776166988980548921972513198852539062500000000000 := by decide

theorem logit_d16_T32_b3 :
    row 69697605318441022334226177940442255469464091922242142652429798973740275926675343868929025441670210256383479096096426239149596617886909760655529497510139612476168142626022114923949021889312132578794596156341724602327996429538974771254471347502459787472287943680024097649296291932796471502762675225709871935382571932302665908905183240508828434430254822637955931552333791736799039988685879782672649804905418856563208261015129636110496480060027206461952726741628587715289828325978754651106552471460053969942368589792653754624033020076831778024883714019047931450901191243287677597154774308412990461267247126831243357863548818175109627068612331731285941885389867422873066971078515052795410156250000000000000000000000000000000000
      100412682510222447642907484121902017246183544962141479272446334775102074656591642829250200200536927853464201207735798843370857476492289610790668984562615499115551914150679681646471231841862617545042072811196909648025548748847154538514744515216907328358878173996779604639193878154996938985360874401125928101323216044652195599510340505198716224252348612935777432499601213022292944373031457902689885812275845115029766974990632761481617945679264322942898579269706085256511847382835901385875271766582045526564771587205998809442269627196580360423373299040942683082491674615457434345837373450575094152012184194605115612128031387170788474649326453781467481010944132245426618852637255221898457016010046455045896209771948898895855616
      88756445758355620758659213488085177982200044764990892810557930994470754885088917166153035043574091320946883209443478013455302955133501672262850024820549915582012538876637762003353296532108580271414359969940365872667343018776437576684720477761564640868708275657445704271747077182154206852287413764517679792868271090312699555360936411780157755630682245913623442603086752555421828581163738652476940152456951788861109100465882108548291632883086801945403390196775113402815646146338225094747844460306517472108955653957631087615845747091770463996302618326933029600418362255151498820807038419979118441881632860733171750612496329208966795247641599806635277109962000147790255846194907912352647018686053532759768360689488635195295744
      32676793651578977961718467439411851414034004793952704786425413535867917847565381541149713725482781187998198562869777242483212249782810703019877781567064279748225874692192241149664660982073874624581388681204493734337226692052061787511769835209022705778708394980977258110572229898305502844285704920849482633580894441330499135158412014363181435669707386527450746503071511707142014977312696169154583492461708289396822750176357449775340109224371582990033967756879530746070787893406451634463810558360843305580071337766721444625042306708508876777123664125398807740647409109037871431593698510059830017951100405210367168631725774369847609510092340879464973509299912818546096962998530999915346105384578298210004028869580610174255104
      75993483585351691824271565362388049193133160315399199966567187085783776829930296543700378342407353420191876603913940532571760754697509174124183153247810299038068872717012019517885487137263714261496630571987223048503949127971762350228672242560321778995137149793775467386444914984431344311626087984624991619098852623271221419942146582368672987803272542942116327822867937323328673773869506634051649850762414541136387523168248267540994690807607086606133221410225346084529915072728477564930668618275260127440432626785198509285219090421474283781343692670060250176124797699812722040942849003593466707155109499078598420439906505279831145995531590886080144150473184067936616700410250932430759756193511390350438744045723495006122355
      11829132351083296347259485822635152618160984766326867447487299881454369352492642378229039591632688486016907195810146184570122177669321570878031150556941113237619284361228253736066872258155706776349425910639068186538676259355280828315530852587022648158100375654613070322989927392549082901333098683570419578980310212854121450915207064824504966906364170379773049418467292698091713477616610789474841107348027892609371027752105438079750992583037755985044392676157212108613453942474036224911243564960239203556217991609324692785106665303122634639071131951106647448672681204712341081350026110846384147308248916452887705175675616850084140498452405745937245603769231408570110799118307038001399660318763664311594966873611601048591616
      43338108280447080448564069085979090811621115607905709380155239743393923283734822835035661642370161777806095317111073248757472146061280113409594738681909138467779559998358282228199851822318642710651542954072444273763351083386932410490586170782013984799173962723362160288939002530348733814593463752205898336361460493316747829766082232314530154116544065387511446583538453396202064736896356763904755933816870990654838427961856498314595523868694727512403999119519098341218577219891711472044845927884041734428201002908999554499924681197153546873194637854947768359579278444898192783597186728505428926700016045279869018853757973246565817992012499905583631401348632884663210862399857379078440927092799576542855644867914372653953
      15955465650185047832870345429400318073258791403297219133996783953060506761506533955639508655020889251952245392026258419181255981339263038583924698030793105345813415377046992748859697745153259094033881191994381706219348970728545794683481364848155618056009958486805301811802846630031983810686379355883536442178171113930907780839068366388272185385599309827856809815952886575752937000640964926345011470928568500682042358484549536023115287707212687006852523318788833372104876901077368962140532499199630520302769207893906955383321438822514099988829914123729886592112992729022398159957860600615151375952685744731624594058459850766527153081099775820051256596337848055930711407714126464802415090519813622172853529721474907311648 := by decide

theorem key_d16_T32_b4 :
    row 1482284140886983547906719930156975051216901260499073346340737912201941632121133615268021808438298742431766699526356287204136386404712924597274715875866684466724062061056893937184679719000127819601100352283309247184927007399049376645602906261988077077318623802222734715631735375306869402619518700546781130570202267657478571847375858847626993614185106905060694724854321091624632360870489630794687430746686425334894620134436350767974968542943286942984237678098871874153299300335485667493151506554488995020475720876666681413445146694342342501397266487384265903252672904045614671120045113329963772830770446707782519329563321219869953006233508791160161090444489367934366441659221891313791275024414062500000000000000000000000000
      99352702794241046134238712023211221719902269629958432812143434620559794175128904931249019135084391339207218810986307897593162467452538782051589288146136647580717545732148207081530162923275150555996357541774900493739979361678165322762339056805000776490452133683588075002359267571489030335835070975720520426147216064861276453608895658334005825605332385190185654303221386222251238707502469045121290320575922145340958150953763221580106963556569144147175815170460075251054053426197929555161893334329091449809890683787166445327914291443213434451146745625573981231209398080546977688384126003246897064559585551793133647961307548517533528933587842733187777298338742382926805395175472947126400873620197584695247625937500000000000
      114652344085550173083405652032188261722950935628613324398818166646667394719216597208400316879130320053382018623088977413992690919151219357970846302273418913805716671317771342169412979114473704439004540495062998851448918867026856927436504396577103547068142122564041082059812417243932629996740341930744138752553269558516316619339292477499911897567921490902351938021546555156080206405341590219915664206262181559321796108990347713548333681116829590238584147382548456015816102972531539842693174475384287290085902123746148621388662671429122601733646162890314381999172917445563879509670596307858325741167059154481181892258964617143192415633975522629701793582482388975346570601839705385876421889329738430953849623718187792446716
      35190176713867394184993184817552176438069450816968387707688397099058906439994491587828492158533884046136532628168508568309705495541218429411167394984634365007336382005035528572077036669367493960538587270814352147301397687053338622771969804171711442582737986853636318239686174866647436777995933966227976619879930423249987199537848403037022247198091994828342889643921140631867071975974689818792566385066987822564843807744397576239935051317596044712015490607199409185202430214069258858524864247830506593009782061740446345635305806240880934392872009548728466192616584988496029415466492317042953217084518057094435075507251343807802715225099852527018570330134895442656956242993234042160111130215227603912353515625000000000000
      87980220455948482914861013484732695818333708609925082178099192389385376992434722666033234455506992385500320588908184927509237458505433876900333048251348731750747306294918743489571171901452336341580360405800960722601997187958374398578098945522355213172031724538188291365980243309833800156586720483794677131417231553200769260642884186172381727287604525913695117726715958034485453007623738324533373180864547727339079656202433507919565600527099284940943411037749980387026221523391519854877312142643082402175330284209713531377212899141151414233834345210110327833173322778220525481739333222952783385526104103115774499373192796696308838889691088502158943850497779965930036731518315529461808365054689831229713190508764705199027
      11176215198684783897231267805502245999726125704944998663652541085489145660814479758556554448710050352483754848285713552771605349544197809172153141130312294658004600083666762266933826725897529827073735007381609220610775920872092530022975145055387141220891812989332444628096844853713672012588631045901777807189234830722965728410968781225344131680599706458554464211762707871359407771731424596332046722743370388337385470343928579360414832332162306920103070988913559023131766600205544153998067501506600720882003607849256645958313671109077365696517239446851026872119831860081059185971638999948087309748650890822950825545648918250319189656772141391188399253209850177464394284958322756683871540142299968780742095813209456968704
      169604059298151143614505402414479677104957005367771189939080128175543483312450587586391001300488639132221921040072451795847175915904170647885867311055353422789521703132797843445877188039162284673083639785596152147113785306252746934077669225705774477911452844029646571094397066928894423072101097530686595787800694613189817484229722599851940676875623507251999908315897270940947050895475725177390035808080150235683130338743117919450197753131404719287846371867675230792627371261141331128244340939917584748647784206725071925131157797972074854635571246879163286981025025807047159037974254893281546954389140761066837118726279019442592330819490418091274842577636670081873625150650451754255061966464110104961316011417437562791
      52056474428797920392001752688686651535605696474805307259894078548903707751471141402113154080671426103752267201432704982706664934232571641140780170095612965987183997048869125106622835309715227752276016672802296075889641548895471335461493793153419293761446726114846624614920377021667805884609369772526592632958476957470395265588533140587311016565224844420625576396333048271992710023631197956793737256016254175391780780686978663076826998990526693360969660661537587552074600908386477601368142378447494960073642103166340747981221606865208482829692321817645660048249386077656848247731497510418569847758162806352714608738537490839944845007544160542926879186590082015764728170108334381893655518069863319396972656250000000000 := by decide

theorem logit_d16_T32_b4 :
    row 47433092508383473533015037765023201638940840335970347082903613190462132227876275688576697870025559757816534384843401190532364364950813587112790908027733902935169985953820605989909751008004090227235211273065895909917664236769580052659293000383618466474195961671127510900215532009819820883824598417496996178246472565039314299116027483124063795653923420961942231195338274931988235547855668185429997783893965610716627844301963224575198993374185182175495605699163899972905577610735541359780848209743647840655223068053333805230244694218954960044712527596296508904085532929459669475841443626558840730584654294649040618546026279035838496199472281317125154894223659773899726133095100522041320800781250000000000000000000000000000000
      14050148267879289405841911223470468559656814564816606787129333859325762665184426244127514513446201910028685202677084829289733553021209141352496752803270011028781984478931215895027017155038959040517434360659963190215935870193315132170037813856957400457646550228193034221085524595324090056348001304179289928269905267335066826806565532107319908998490937146684033296333907415875403683778500743564293392374333878764867643824630606630464231410314903077119964132054218326560756823884594018988691460757007564573999174449862055541717721973743531035446846112014899712685775104892914488724904615347690008638955466990687439409867611314297249440939302627897053218701396294814984109650195240945233870992803779229454975055770778415235072
      11221338193392758676021177411779445933370831399204921903387072217266116266559307620005304618136487228641993576530470508446341383571926427649120631530321397641046522386522710541595276823613090911238192293429344073029997145453770299896189016521686637707139231123126308180974852723655062678751017192445129632532983202658797464072529142867280744931973706292624204809858926490755433984460538823382992970039898580665088767988875757158874667453501940218905779040054126663368823205744364238042784449221304913723598260984840218874582513416103803663277939321846507648771039941639092535718270619665831336616882194223757336194666200167854117954752287721597264869067053726684579594140287117454951812145338907417164591191537630353346944
      4675338921681915468171149607195503193422163666398409055031955271516628303912152552524442921104348135106563181735210709249035102572611238220040315540695165123944541923150648935803455933153805331294488999590947909429650003072543149055275260682473835292245091650830590400457710923091400213955544321856097987957419506185983697126307030871638411831892917493863667116295328922437371743787712527127209267970331096549278595138714072930906596396030411941056508329620628992887434983051560756183982686859884521785719276773735062716340110195753868016579807819661479673354238411762977045410483905573629858011775734244063831863511195332227761773828472205055675019803605300129934691176927154037561556279862776167774280498047915257479168
      12085609112990031110262231386251084694539737682385584122193671913148927697134010926765000170305904273356426603067041460204476538947531390475173422457124256256211118598439683618620066884722571934795340461357604761220283819957557575818306166893687186344747205985330622637639649181007170966145046957832077976769867963227729104954332458629368026037779593622050339186383854147316644027876125714327786518803846874960266758878352854366075382911135662166468546777427244352562015335153989899237555162234387319887228546773951543748846426721818605961137462787942928342783257280973556688520997905686480383652995028955123127904339627759943296439583478119558131091317518004257769101819169208284565303148494526118267370505958910143226017
      1872598986051397138160016965063851692794859786301199711932420019680971650861593144314125181691504393362834903016870308927660265657662677481100906797681235908440930101557501925147969820073747596362835681573832629515845810407019889991947285064257955479786887009080035949137075892617124180853626268836112829036237842559493200228860365215656860110515648466174505472069525184558629073120504055223184304562428631998461738660527038773887038544667604986131831652761435233420560581959945716716211794067227499783896460254667035893197788221210702892342406681705444225707550351977399899401409790265553002166330924402834927721957261809344085784061732119492622032331789844499901964077092398991819228748299791369978232690806433704959552
      87666704635880927156415448529526921354459620306288452370211501697391533332494590781291442329191306473765574816644300847237042059155675216008754933830635919070675956144708676106213100184477272744048377292416750570546852698857580467938976691575676857087025243149424282663866036903555177177742321815977575254163931270771855188066633928650630819781044580411126600077022863209026828003597959557679632578436707661446005999913091852803708339480483907960201398750422864557568931294877845609709253509541444638465611413944064209957675886063310966119358900951925841006023749544055410435298989216139307317319392142373104189020829688811360296521502247824978631789586357239723278079220993105116811032385460214196598368683887737135523
      36526085325639964595087106306214868698610653643737570742437150558723658624313691816597210321127719805520024857306333666008086738848525298594064965161680977530816733774614444810964499477764104150738195309304280542419140649004243351994337974081826838220664778522113987503575866586651564171527690014500765530917339892077997633799273678684675092436663417920809899346057257206541966748341504118181322406018211691791239024521203694772707784343987593289503971325161164006933085805090318407687364741092847826450931849794805177471407110904327093879529748591105309948079987591898258167269405512293983265716997923781748686433681213533029388858034939101997461092215666407265114774819743390918449658436427938810736566390999337949056 := by decide

theorem key_d8_T16_b3 :
    row 1039600218459992768829272369282510522668111211546722150561570625424612738938533343710549224318493246364444903824906161699900176716208946650189412942197373603062937105759832713506664930441160556544
      263257230949559634325092770984739252279667102000653239802981375803267046778503476731040108032852090890030989939453755557156141938416744260825835569010149550195203751775962206695131307757318576128
      246279775535083427128784376193470051611260817074822979038444486292781785301207210125371196799645394467108370658035639689775479206177070650775916402432490016540430846829499038173313175188925899080
      94393734705252854279072469513022153984502333444782269534379058286529997127509225173682983137515084467190053072779299505587926752307814458431625433540453821767960161904225954064419970193679312896
      253193528990570534290818987025616659798628195905415150650080416582533124020182895066562361480807121223168982150121648754174473959349270774460988012964868334444882459670374411199129544019209963961
      51582783403603659287592358241930226735539733152852201957592713292286558501226006465582125331847993315927622525519368434121457327523129924904587990655308851185283075577983968882882751224125892096
      30784971941885428391098047024183756451407602134352872379805560786597723162650901265671399599955674308388546332254454961221934900772133831346989550304061252067553855853687379771664146898615737385
      11799216838156606784884058689127769248062791680597783691797382285816249640938653146710372892189385558398756634097412438198490844038476807303953179192556727720995020238028244258052496274209914112 := by decide

theorem logit_d8_T16_b3 :
    row 133068827962879074410146863268161346901518235077980435271881040054350430584132267994950300712767135534648947689587988697587222619674745171224244856601263821192055949537258587328853111096468551237632
      83028405147076769663294724430453510678618155271085662255536685413129892786656362842280933198177080224091564502559931318258294113414734597759810221378761619790630128976176700430452405195431160856576
      65792798185018543592398059886832554682074381799468797739013486702669267611820473827061707009833204879148163935905166755563521776227638092082879752527307654198226841100587584103696366846553972440192
      24286137943727120521260371391491401964598909762435865553464681575338768517841470577720155258079693746392343849926303692355388412643306585108652359907966694544815877854840395569071586465687973249024
      75148938073003000198396001789321006144620785975021163673054503881710142423879726264717194949541422916416309467144205309413365046826255243750465932521945370874301444047471509838844443278706761960627
      15818290252385029805865103098352964764188596201336035828758550351093243859852287716137985011398516177591590482986662648411649799153105266229842335707337415881338130385356102606003219577083851047424
      514006235820457371815609842865879333453706107808349982336042864864603653217347451773919586014321913118345030749259115277840013876778422594397498066619591048423647196098340500810127865988702909689
      189735452685368129072346651496026577848428982519030199636442824807334129045636488888438712953747607393690186327549247596526471973775832696161346561780989801131374045740940590383371769263187291008 := by decide

theorem key_d8_T16_b4 :
    row 707505704229717301008810362428375216815797907858185908021068897858417002888724081136345999883419014886913892880838915601320953598531088692490017141217657035417832196975441707803146966550234267648
      34013752811487168761281487124346571128562793039924869314748428985454416881082877744675939355107774820613864360847737771808117981593914293506715858628194520771578912489796226481836550191592195840
      36863454454077354041001361745330059453685707702874628149614008200861562799965173909938209410766968169379659147778227667665555640089796298706194082768570485435235614314178949412175975079099050898
      14756781620873502296265668839695668574106998806384338123442138200961420399857266863993110031483851760729636707051806766953356723372489829461331983223412758238203268070493825618322101307282381312
      30842394889738923841663452525598663966365476896037823293449146130741243348558133673590687579569104333725762965430062452554695284069311425837271042942906793803004174518303624903358160294547892917
      5079172664657276172215932810594435532616677603052605547637930819419042529768250639556941526556310739896225078163238570600817553278961249954016509941495103656803253752538782614107494408487565824
      18431727227038677020500680872665029726842853851437314074807004100430781399982586954969104705383484084689829573889113833832777820044898149353097041384285242717617807157089474706087987539549525449
      7378390810436751148132834419847834287053499403192169061721069100480710199928633431996555015741925880364818353525903383476678361686244914730665991611706379119101634035246912809161050653641190656 := by decide

theorem logit_d8_T16_b4 :
    row 362242920565615258116510905563328111009688528823391184906787275703509505479026729541809151940310535622099913154989524787876328242447917410554888776303440402133930084851426154395211246873719945035776
      44194558082463146252044816378556116183218491417935691767950047633335818100165049997868151551178504033032825351882877975743278550785797918424875096930614667724337976431521383471017458512390254977024
      52551804880361848554475160470176856307916045947401743417911046599895025886899978841571897598725013943668692453669113995230626382978347487821676771713919694955706491020711354742578935222305162768960
      21733824822108275684950843039704782071093704788733406579517748813510308663250421731892610501267429430354573848499179644465171687288012186538460122074490998770120845509497622841573293547355257651200
      33413616122193153383739406785643110228747491732215659735068597694345059371484915274015036514394645140557754774098240222241539979635222643728123160261377387696475472402262105553810979090721940021643
      5259612573526328530731053018639079190989493491363827079719851012354869647784522084359792092384167398978185029880727073970677574993295085287106330362672409802785020048341671474062459222992148575744
      164224390251130776732734876469302675962237643585630448180972020624671955896562433879912179996015668573964663917715981235095707446807335899442739911605999046736582784439722983570559172569703633653
      67918202569088361515471384499077443972167827464791895560992965042219714572657567912164407816460716969858043276559936388953661522775038082932687881482784371156627642217180071379916542335485180160 := by decide

theorem key_d8_T32_b3 :
    row 5111761600764736994923458048639821745850818529290037736573400840474790708804483155757054047498535591962435780901953702007772510039192128814344273013222642504341319548394029569779346850463983190745946954980367787930946805481954014438221040489187354219279235214919827437313982531426203796359357564700745015824905563607216711567301859849552524646665151297520656371478261073546326487314545504157696
      1281545073387155528180820484531544425335240106612256890647650375763887809926379073097228411419990250082030383987498235519615083403464540636820753418909921287918863927428789681781675847870601168917371019704149314228817640712629156913522529083532613943916340629060239184257898437813298419380658438909549497765285087192282308498514216383648336640839429182197166429983603055094415063629877007590400
      1347545375051642573974875656938408858357839648968394574139540695564275099705506040801851785378539490504232521496921772344190818977584676056103076991310191819201943319220714645053650375893928850863425950239789058865236440187857793559098176697355450860186722084552889624825065274587858244201048853314383991508093872704515229330205280483045489777422174456872070626404087576768265401161428341226388
      529144516887808438806349253394599067348868959399654569600789324927362615504046127394492721622143447848348619473207534625084689567351797208634471306209958835203101139366612542100921384982791079649737207685545871596569077652549293263295825854005261362210771917139601808647203415371232538573063589144445771753933894196226540400890110678931057161922390295066266011393359669108891705583348628474112
      1281689648988557545459385400321584221017223826369729997780587044030086274543562752627957723759088792702244436133527420367291678311831767932880753532847768741292111818228398894461269130992331294901861421094073813034679518095481281768019864151993615970386009234393107040022768698497029916026580980098897944858284449922795943400514424411541564272130364590023892907242574544323235013607791789377693
      252993765746002209480240904264763311087568097146038265374360221552515299912046486905561351807350660714106946682294917806662080054108237411953182251233964724841396681772753421075441435972878870576948918392948310290115256479299986918338369221896673858755903644789354936842562843541363985518561226200137934838111228331199196284204018360994829014952112372893200460248042602167124430670549891304416
      336886343762910643493718914234602214589459912242098643534885173891068774926376510200462946344634872626058130374230443086047704744396169014025769247827547954800485829805178661263412593973482212715856487559947264716309110046964448389774544174338862715046680521138222406206266318646964561050262213328595997877023468176128807332551320120761372444355543614218017656601021894192066350290357085306597
      132286129221952109701587313348649766837217239849913642400197331231840653876011531848623180405535861962087154868301883656271172391837949302158617826552489708800775284841653135525230346245697769912434301921386467899142269413137323315823956463501315340552692979284900452161800853842808134643265897286111442938483473549056635100222527669732764290480597573766566502848339917277222926395837157118528 := by decide

theorem logit_d8_T32_b3 :
    row 654305484897886335350202630225897183468904771749124830281395307580773210726973843936902918079812555771191779955450073856994881285016592488236066945692498240555688902194435784931756396859389848415481210237487076855161191101690113848092293182615981340067742107509737911976189764022554085933997768281695362025587912141723739080614638060742723154773139366082644015549217417413929790376261824532185088
      391656738011570355640963539627930398172613184294683428426801172384824402079947938106129174091776999953767991505270062577026348064272391865712429134648430911064477522314383508133004162749209770600290299185876546600426626675746624530755806952772020376849027127990644096655770323831953580353252847488892308676389303738632457345478953459615615853257641289120969025886586643215303790220117924392929280
      361425236674986889608722030187657594446935744920346358166767426639635538500039725234655673988832723208706727810316083217045530331861480453898895414050195454393303695148896483887058475213963932318598014001910396746284534793321513899361543961612596405045414939955958198370639291694350795013406081927221269709041284363281509887062579974992345174238892291751221441623690818220560800455512438666741320
      146794668792720441642086629162110866068853113065627105655693615411207252940132287068834720450894571488110269271230694284217733114351730995097953032554430490841697614185288782811759797828421064665309469093169965452513756577830266649649010564927299760414309625256282756359517868899033305065650935275348644249014346378436298024564398848934521033047886710474401948516675913873331854760841755124123648
      391051503188077884186405973955161701061215669992214354787536473008220323100556354498875291049030373537541559840507826756021957151436175031677272147541358713628550334064406992170978821779078748396152221848610792337113600798281827437891852039968947251687404406677228352813983071358494203880936401552433183913771658334593381811131324214886958217730350686771415624282562340970421289786858368248129553
      66657407182593741901474009485516902946742122413634383994474110958991516737225716615637224570981349485880108507197349666204773563213206170592387654065433114248195242181583497807421962442044971037456197283589863081345999206123599566012233190425152598279829695729851606072728842816927827862882630518873565412994965719096504723594559521662949593715506723973563715558911789674287584665413678773740832
      45178154584373361201090253773457199305866968115043294770845928329954442312504965654331959248604090401088340976289510402130691291482685056737361926756274431799162961893612060485882309401745491539824751750238799593285566849165189237420192995201574550630676867494494774796329911461793849376675760240902658713630160545410188735882822496874043146779861536468902680202961352277570100056939054833342665
      18349333599090055205260828645263858258606639133203388206961701926400906617516535883604340056361821436013783658903836785527216639293966374387244129069303811355212201773161097851469974728552633083163683636646245681564219572228783331206126320615912470051788703157035344544939733612379163133206366909418580531126793297304537253070549856116815129130985838809300243564584489234166481845105219390515456 := by decide

theorem key_d8_T32_b4 :
    row 111322808194432050111666419725933895798528936860094155152042951637006553213964299836486954812190330669404157006309213954835934663075739694179053056732404214538988736831692199519639109187882300598467289241794676270496174874940331869987924881764524602997636678013809575301504508462170660454048231409038447011297943385223830607465684947834699425638485517146005405423304352268342221279294546534989824
      5875251467121637833703065042985927986720482315862441976717087009687250726447372131175987535849653718046344703771596434177471963356955586675949193908289625920706058717139555102061019482026960676582786948764965492073057238383728916652157513294503863442892639901035432043757046532277273686843925473022416057229480222250590646965110152969223483871665982045625778284023060520974576198695956554574848
      6932520218896754748457644540978510555546680585348488609330760127823356454166337436496478463536161575026370754790916605500977360467285469869594699429747267680417937319578005805950903101325208826195549714752722191819045261190725494363379287552748297439461515937185845423696251409525790958562972847520337907316757031574394734692476756191866654936681416670453993054732715319486469637452934315213162
      2280290944187030480743456083048449557904556175033824231875139319401495531579456575057372256353746232571059677595638428371698306055683046817849462917928818166591643942416452777817760180526584457779011100888871208806775301764494311725827673397941415592286209913450397276571251944829102375926161390633460841616717017582503149609802550701781300271025503412722154574515188202956317214804445889980416
      5023662244609951284817949842818071571264300604795936047696133530821184423627484864716149179158413107432635492239485924102959945979355176246449494007087321565650817227201237233954896167280736738409458150924459547158434606996815593313926842825042451632666881825079583641890268814040049304818029909263549155918823412453622785950033587097556322630903760741905557700419836900189574325655981606691831
      954919806824823449153307175698333762798801494373819713050452861926954913647205509302889239800416363919638860206437178779459651581677551752491728162734961585749599018240479534633610878692136134474862403186188549773096638703234191007969625225190686164030285572425312153682683137621123440346698094498066767456181867653831700513289947261873755408563502654600258224557768338603908801839637115142272
      3466260109448377374228822270489255277773340292674244304665380063911678227083168718248239231768080787513185377395458302750488680233642734934797349714873633840208968659789002902975451550662604413097774857376361095909522630595362747181689643776374148719730757968592922711848125704762895479281486423760168953658378515787197367346238378095933327468340708335226996527366357659743234818726467157606581
      1140145472093515240371728041524224778952278087516912115937569659700747765789728287528686128176873116285529838797819214185849153027841523408924731458964409083295821971208226388908880090263292228889505550444435604403387650882247155862913836698970707796143104956725198638285625972414551187963080695316730420808358508791251574804901275350890650135512751706361077287257594101478158607402222944990208 := by decide

theorem logit_d8_T32_b4 :
    row 14249319448887302414293301724919538662211703918092051859461497809536838811387430379070330215960362325683732096807579386218999636873694680854918791261747739460990558314456601538513805976048934476603813022949718562623510383992362479358454384865859149183697494785767625638592577083157844538118173620356921217446136753308650317755607673322841526481726146194688691894182957090347804323749701956478697472
      1609366654769610008003959565979153922512817386214882772818646463865763991047824490328506911370259199749757258690495362052354434381121194672648821733722233918847237486026482231138496054190096692161493636985189635600457039414264603748739849145621744837268854074332553506079859815849646179315712868646772612111011266000694846493071571773117443409325099532280635372723163261346751004281674183786553344
      1538289594237051258958134215213589375945875240858214391758215276176610827091116515399824910757223367527674982284696728980948647250782162900736031378818822438663629295028150790692974186497906349002267408995429854503825221876532324820866920639968959439881678590117696971626230122412321255514303509264534895760383397799983407770138941744706860762201121123676060519691085735084596088762637949000970672
      764987078723542781771742632169347181344753210241552949585291910719204938708938501694413296519104513480426896169919404783740543080015471225408732639545577937548459673577468526024769177885330146862186779091851662204077270049948572713632260793536708433095777939602536365830461568725393449347153738432226116231943815475043794483774628376862023686823958413968974094749732433992306187504980819451117568
      1431680655578871317497920234760125114091753900802087295994224610412202214858936060180580199556283373193048831674881367563449735644275649048220868005885295493579429694681659850300038436958555350338205342215571215638329171609154345595843987985419557234857746794549936811166586780294676587553064779711657602154259152417661873383298892525694833199926621403388374991130288965625286640184105996841103413
      264701505286682272292063512733217584630419056732537039613313622851091102689970959203657284691369494486956795461406607236006344372570622202384858828398530143932939261289227445634587924836925345616117206577857548843350386569735743592544844633710721990426215336803270460007112146820497868706961616275797756399618617686431353698762988621400625329794015744602831591945976316462891611446388383755176832
      96143099639815703684883388450849335996617202553638399484888454761038176693194782212489056922326460470479686392793545561309290453173885181296001961176176402416476830939259424418310886656119146812641713062214365906489076367283270301304182539998059964992604911882356060726639382650770078469643969329033430985023962362498962985633683859044178797637570070229753782480692858442787255547664871812560667
      47811692420221423860733914510584198834047075640097059349080744419950308669308656355900831032444032092526681010619962798983783942500966951588045789971598621096778729598591782876548073617833134178886673693240728887754829378121785794602016299596044277068486121225158522864403848045337090584197108652014132264496488467190237155235914273553876480426497400873060880921858277124519136719061301215694848 := by decide

abbrev twoToFour (a b : Nat) := 0 < b ∧ 2*b ≤ a ∧ a < 4*b
abbrev belowTwo (a b : Nat) := 0 < b ∧ a < 2*b
abbrev tamperBounds (d c w p : Nat) := 0 < d ∧ c < w ∧ c < p
abbrev weightBounds (d four three : Nat) := 0 < d ∧ four < three

theorem aggregate_key_ratio :
    twoToFour 4738199543550514283149529329532074469590530132011150742191382348570162274016310274692033437776829912747131561596809313428161024865199813168159242850215116992310856213542012814148024108192453474551894904544972976626428929406230459934594085156502766206715776113999715078662691158474539838120448937876903976488403810099146664291096665500986904836544111646275613406555173794266229054260405173867888734637940247316053410395650550716104357239733476704667953439688849542381975381159481860090114525350500464643925555039092589207732685717939102387595197481814385673143116640249324047149910054514233311422902812303224380556334764891125037921390861306851353067680487160100822287505703598220261959525750662505276309279781306879257747
      1652622631154356232238561252412655090289995749358319056730984067277660103812147961932765926462931067189601984417432124148649303311718007723630169268499338062802519156985018910360046524427306900359710573318277171114658129890300167060008122736306954954018778688893835151808630468076034304024360918904143461814922242348617292343276663491444297541907493815211747033752311255106162866791020636923317524996647636942497512766765079498476519414203919221916683972118053332140380081353751293576271509144771301847948464696063516099476397096184563585236683098711622302758413648430677041394992123236559178970000888075329377304447117291553500579190110348891510787289771648437322132958437530041351237741764634847640991210937500000000000 := by decide

theorem aggregate_logit_ratio :
    twoToFour 114033543963398381308624452996081303644364269944131641299026801519380367755985860679127411542984152517359179991843902096767638979373531186903651298900944470776317193510469455508188633942415769246947044298996121229010779107765781290619896370401616011283397709460533220528535535499138540020519874329031288034864210793765218500865214715432080878736069844180630264131197781203128476146248811599117759289460164766671623874751219384286972247160857207916086159598536292092675500418702692560696548098703426139153698331867559165469245106515231265663851711194388522748580877473019583387814894485068854489681355780204772656503329010672734023808969392877854973105955444521288851499823030049851496693985321383946607542061904664384847433
      41518159239612123189964511256823700367323239026475401482841837240807245948028972121164962436075644359327756135016414642731190358964016426607375603838351204933164902229592104963311295569851710950599558171752333601451701041902740480125933489052143916267089383650993376317209057152333884011954111165192715364446224859711015329481727859267562227914608272554560149563717436834155096392179980490281394677108630549950549823700421403827651790829701215470006478312372359032578928448617901626319502370551554479316015682826130735923155480188109965326564974906533681451062912070527360515968262442800444616849407390909475982824069493491718252107713933739994778445754524862072049667331711752188599527530601085835230440560303904664664064 := by decide

theorem fast_only_aggregate_key_ratio :
    twoToFour 123755207
      51653120 := by decide

theorem slow_only_b3_key_ratio :
    belowTwo 493734045526125729129801586702824784955065538472207752979293884115890782459047333595862197780781110315672165902899950863348527
      446754196950018756498073859688728538597326102882902562867380461802528518675432204265215179020609141659290590250580000787960256 := by decide

theorem tamper :
    tamperBounds 761425941254877516232377223595588761719808016269571887618337860418417533402246101350499920155146420677083669793632442651294074743317099597306698932273466994430862138007689975712889353350459392
      104810847351113278864004899623270615164272888413631331839156953666282835327080671940342576691698759577045078283886322940511516358836229096099981226461460179738245157016893850337203307257354552
      34204458175980731392526800924164546700109971192337199809317184485599053828656201728221761468109316369070923945992836289811356689447618198514101982216515571445766726756023062231062520174907661454
      17847984773716075739848650888012045815651961750158365839072781132439320881131579488175696358729897210923163466494460753953895124856124521601555870121354909309513104186695116164574097228103349015 := by decide

theorem weight :
    weightBounds 983840476375344040712744577411230765901304675534041078317970295593064561135628902871649336258632253751712159341457395550395621345844630300554399906864021732150907970169631449150158300199192425182462864590423133062596940874313487229492067305762190521481078065214420900373443975388726538092826464379105736465020714155996154347682063840998166628468307258998794533301195301069151274936023171484982496275969810492855832606615888017264708172945452008848129197871305119479872230540290980321034335805544821311964755270082132969293077850940600305246826400301340168080262268688215057848881835354933900719641467771880680474264752044533111074997577816247940063476562500000000000000
      87662558209586909628735236866209627354434219183052605933685686425659323558807723366285529922366097110936072931785414851236067896407290057691023140449619993065941787453880636611566600334717151580298308576089948152404307788955090631987467489170641069620951858775287885963494654536594516278727392482255555450005681930395961240170295173161515232282102544082311114328217841719440598846832028107784020570482350528356942951176866088599906684258498689226407418230143574954493205654902237931735287988815552102773989669320781180386134647808215328372030188869030490522900477953994173660154726758552869236475616372824314917701439734885355470012759416914390223794354906092325575515
      399848421741979020446327442202273555572921875052941608792816090303837327562735621797199856674909058624875725749734849059541786709251080694689159971280914492987398127202934760731227991961951299773666348500301448441988111632749459751045651910749590093494756083736124213964179051529490540033156393851017107677773723240974173984193223371044420580661158052561787899135835991398945310169064427675243959903000905530733384111070738429323207450294163939052866384404798110460978239414722894735463786460428383112727204252817363356387538679372140905710135930719603508513687676706033213121335507653144152741429152536546972062948291117569125048182557629377305576913697089130921618379 := by decide

end ProKvFwhtExact
