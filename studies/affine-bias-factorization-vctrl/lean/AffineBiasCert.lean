prelude
import Init.Core
import Init.Tactics
import Init.Data.Int.Basic

/-!
Exact Affine-Channel Bias Factorization & Quantized Key-Rotation Error Decomposition.

Pure-`Init` Lean 4.36.0 (`prelude` + targeted `Init.*` only):
- Zero Mathlib, zero external packages, zero `sorry`, zero `axiom`, zero `admit`, zero `native_decide`.
- Every public theorem is universally quantified over `Int`/`Nat`/`List` and verified axiom-free (`[]`).
-/

namespace AffineBiasCert

-- ===========================================================================
-- Private constructive zero-axiom `Nat` & `Int` ring and order core
-- ===========================================================================

private theorem prod_eq {α β : Type} {a c : α} {b d : β} (h1 : a = c) (h2 : b = d) :
    (a, b) = (c, d) := by
  rw [h1, h2]

private theorem n_add_zero (a : Nat) : a + 0 = a := rfl

private theorem n_add_succ (a b : Nat) : a + (b + 1) = (a + b) + 1 := rfl

private theorem n_zero_add : ∀ a : Nat, 0 + a = a
  | 0 => rfl
  | a + 1 => congrArg Nat.succ (n_zero_add a)

private theorem n_succ_add : ∀ a b : Nat, (a + 1) + b = (a + b) + 1
  | _, 0 => rfl
  | a, b + 1 => congrArg Nat.succ (n_succ_add a b)

private theorem n_add_comm : ∀ a b : Nat, a + b = b + a
  | a, 0 => (n_zero_add a).symm
  | a, b + 1 => Eq.trans (congrArg Nat.succ (n_add_comm a b)) (n_succ_add b a).symm

private theorem n_add_assoc : ∀ a b c : Nat, a + b + c = a + (b + c)
  | _, _, 0 => rfl
  | a, b, c + 1 => congrArg Nat.succ (n_add_assoc a b c)

private theorem n_add_left_comm (a b c : Nat) : a + (b + c) = b + (a + c) := by
  rw [← n_add_assoc, n_add_comm a b, n_add_assoc]

private theorem n_mul_zero (a : Nat) : a * 0 = 0 := rfl

private theorem n_zero_mul : ∀ a : Nat, 0 * a = 0
  | 0 => rfl
  | a + 1 => n_zero_mul a

private theorem n_mul_one (a : Nat) : a * 1 = a := n_zero_add a

private theorem n_one_mul : ∀ a : Nat, 1 * a = a
  | 0 => rfl
  | a + 1 => congrArg Nat.succ (n_one_mul a)

private theorem n_succ_mul : ∀ a b : Nat, (a + 1) * b = a * b + b
  | _, 0 => rfl
  | a, b + 1 => by
    change ((a + 1) * b + a) + 1 = ((a * b + a) + b) + 1
    rw [n_succ_mul a b, n_add_assoc (a * b) b a, n_add_comm b a, ← n_add_assoc]

private theorem n_mul_comm : ∀ a b : Nat, a * b = b * a
  | a, 0 => (n_zero_mul a).symm
  | a, b + 1 => by
    change a * b + a = (b + 1) * a
    rw [n_mul_comm a b, n_succ_mul]

private theorem n_left_distrib : ∀ a b c : Nat, a * (b + c) = a * b + a * c
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change a * (b + c) + a = a * b + (a * c + a)
    rw [n_left_distrib a b c, n_add_assoc]

private theorem n_mul_assoc : ∀ a b c : Nat, a * b * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change (a * b) * c + a * b = a * (b * c + b)
    rw [n_mul_assoc a b c, n_left_distrib]

private theorem n_right_distrib (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [n_mul_comm, n_left_distrib, n_mul_comm c a, n_mul_comm c b]

private theorem n_mul_left_comm (a b c : Nat) : a * (b * c) = b * (a * c) := by
  rw [← n_mul_assoc, n_mul_comm a b, n_mul_assoc]

private theorem n_le_refl (a : Nat) : a ≤ a := Nat.le.refl

private theorem n_le_trans {a b c : Nat} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  induction h2 with
  | refl => exact h1
  | step _ ih => exact Nat.le.step ih

private theorem n_zero_le : ∀ a : Nat, 0 ≤ a
  | 0 => Nat.le.refl
  | a + 1 => Nat.le.step (n_zero_le a)

private theorem n_succ_le_succ {a b : Nat} (h : a ≤ b) : a + 1 ≤ b + 1 := by
  induction h with
  | refl => exact Nat.le.refl
  | step _ ih => exact Nat.le.step ih

private theorem n_le_of_succ_le {a b : Nat} (h : a + 1 ≤ b) : a ≤ b :=
  n_le_trans (Nat.le.step Nat.le.refl) h

private theorem n_le_of_succ_le_succ {a b : Nat} (h : a + 1 ≤ b + 1) : a ≤ b := by
  cases h with
  | refl => exact Nat.le.refl
  | step h' => exact n_le_of_succ_le h'

private theorem n_zero_sub : ∀ a : Nat, 0 - a = 0
  | 0 => rfl
  | a + 1 => by change Nat.pred (0 - a) = 0; rw [n_zero_sub a]; rfl

private theorem n_sub_succ (a b : Nat) : a - (b + 1) = Nat.pred (a - b) := rfl

private theorem n_succ_sub_succ : ∀ a b : Nat, (a + 1) - (b + 1) = a - b
  | _, 0 => rfl
  | a, b + 1 => by
    change Nat.pred ((a + 1) - (b + 1)) = Nat.pred (a - b)
    rw [n_succ_sub_succ a b]

private theorem n_add_le_add_right {a b : Nat} (h : a ≤ b) : ∀ c : Nat, a + c ≤ b + c
  | 0 => h
  | c + 1 => n_succ_le_succ (n_add_le_add_right h c)

private theorem n_add_le_add {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  have t1 : a + c ≤ b + c := n_add_le_add_right h1 c
  have t2 : b + c ≤ b + d := by
    rw [n_add_comm b c, n_add_comm b d]
    exact n_add_le_add_right h2 b
  exact n_le_trans t1 t2

private theorem n_mul_le_mul_left (k : Nat) {a b : Nat} (h : a ≤ b) : k * a ≤ k * b := by
  induction k with
  | zero => rw [n_zero_mul, n_zero_mul]; exact n_le_refl 0
  | succ k ih =>
    rw [n_right_distrib, n_right_distrib, n_one_mul, n_one_mul]
    exact n_add_le_add ih h

private theorem n_mul_lt_mul_of_pos_left : ∀ {a b k : Nat}, a < b → 0 < k → k * a < k * b
  | _, _, 0, _, hk => nomatch hk
  | a, b, k + 1, hab, _ => by
    rw [n_right_distrib, n_right_distrib, n_one_mul, n_one_mul]
    have hle : k * a ≤ k * b := n_mul_le_mul_left k (n_le_of_succ_le hab)
    have t1 : k * a + a + 1 ≤ k * a + b := by
      rw [n_add_assoc, n_add_comm (k * a), n_add_comm (k * a)]
      exact n_add_le_add_right hab (k * a)
    have t2 : k * a + b ≤ k * b + b := n_add_le_add_right hle b
    exact n_le_trans t1 t2

private theorem n_lt_or_ge : ∀ a b : Nat, a < b ∨ b ≤ a
  | 0, 0 => Or.inr (n_le_refl 0)
  | 0, b + 1 => Or.inl (n_succ_le_succ (n_zero_le b))
  | a + 1, 0 => Or.inr (n_zero_le (a + 1))
  | a + 1, b + 1 =>
    match n_lt_or_ge a b with
    | Or.inl h => Or.inl (n_succ_le_succ h)
    | Or.inr h => Or.inr (n_succ_le_succ h)

private def zPos : Int → Nat
  | Int.ofNat n => n
  | Int.negSucc _ => 0

private def zNeg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc n => n + 1

private theorem subNatNat_zero_right (n : Nat) : Int.subNatNat n 0 = Int.ofNat n := by
  dsimp [Int.subNatNat]
  rw [n_zero_sub]

private theorem subNatNat_repr : ∀ z : Int, Int.subNatNat (zPos z) (zNeg z) = z
  | Int.ofNat n => subNatNat_zero_right n
  | Int.negSucc _ => rfl

private theorem subNatNat_succ (m n : Nat) : Int.subNatNat (m + 1) (n + 1) = Int.subNatNat m n := by
  dsimp [Int.subNatNat]
  rw [n_succ_sub_succ]
  cases (n - m) with
  | zero =>
    dsimp
    rw [n_succ_sub_succ]
  | succ _ => rfl

private theorem subNatNat_add_cancel (m n : Nat) :
    ∀ k : Nat, Int.subNatNat (m + k) (n + k) = Int.subNatNat m n
  | 0 => rfl
  | k + 1 => by
    change Int.subNatNat ((m + k) + 1) ((n + k) + 1) = Int.subNatNat m n
    rw [subNatNat_succ]
    exact subNatNat_add_cancel m n k

private theorem subNatNat_eq_of_eq {a b c d : Nat} (h : a + d = c + b) :
    Int.subNatNat a b = Int.subNatNat c d := by
  have h1 : Int.subNatNat a b = Int.subNatNat (a + d) (b + d) := (subNatNat_add_cancel a b d).symm
  have h2 : Int.subNatNat c d = Int.subNatNat (c + b) (d + b) := (subNatNat_add_cancel c d b).symm
  rw [h1, h2, h, n_add_comm b d]

private theorem subNatNat_neg : ∀ (b a : Nat), -(Int.subNatNat a b) = Int.subNatNat b a
  | 0, 0 => rfl
  | 0, a + 1 => by rw [subNatNat_zero_right]; rfl
  | b + 1, 0 => (subNatNat_zero_right (b + 1)).symm
  | b + 1, a + 1 => by rw [subNatNat_succ, subNatNat_succ]; exact subNatNat_neg b a

private theorem subNatNat_add_a0 : ∀ (d a c : Nat),
    Int.subNatNat a 0 + Int.subNatNat c d = Int.subNatNat (a + c) d
  | 0, a, c => by rw [subNatNat_zero_right, subNatNat_zero_right, subNatNat_zero_right]; rfl
  | d + 1, a, 0 => by rw [n_add_zero, subNatNat_zero_right]; rfl
  | d + 1, a, c + 1 => by
    rw [subNatNat_succ, subNatNat_add_a0 d a c]
    change Int.subNatNat (a + c) d = Int.subNatNat ((a + c) + 1) (d + 1)
    rw [subNatNat_succ]

private theorem subNatNat_add_0b : ∀ (d b c : Nat),
    Int.subNatNat 0 (b + 1) + Int.subNatNat c d = Int.subNatNat c (b + 1 + d)
  | 0, b, c => by rw [n_add_zero, subNatNat_zero_right]; rfl
  | d + 1, b, 0 => by
    change Int.negSucc (b + d + 1) = Int.subNatNat 0 ((b + 1) + (d + 1))
    have h : (b + 1) + (d + 1) = (b + d + 1) + 1 := by
      change ((b + 1) + d) + 1 = (b + d + 1) + 1
      rw [n_add_assoc b 1 d, n_add_comm 1 d, ← n_add_assoc]
    rw [h]
    rfl
  | d + 1, b, c + 1 => by
    rw [subNatNat_succ, subNatNat_add_0b d b c]
    change Int.subNatNat c (b + 1 + d) = Int.subNatNat (c + 1) ((b + 1 + d) + 1)
    rw [subNatNat_succ]

private theorem subNatNat_add : ∀ (b a c d : Nat),
    Int.subNatNat a b + Int.subNatNat c d = Int.subNatNat (a + c) (b + d)
  | 0, a, c, d => by rw [n_zero_add]; exact subNatNat_add_a0 d a c
  | b + 1, 0, c, d => by rw [n_zero_add]; exact subNatNat_add_0b d b c
  | b + 1, a + 1, c, d => by
    rw [subNatNat_succ, subNatNat_add b a c d, n_succ_add, n_succ_add, subNatNat_succ]

private theorem negOfNat_eq_subNatNat : ∀ n : Nat, Int.negOfNat n = Int.subNatNat 0 n
  | 0 => rfl
  | _ + 1 => rfl

private theorem subNatNat_mul_a0 : ∀ (d a c : Nat),
    Int.subNatNat a 0 * Int.subNatNat c d = Int.subNatNat (a * c) (a * d)
  | 0, a, c => by
    rw [subNatNat_zero_right, subNatNat_zero_right, n_mul_zero, subNatNat_zero_right]; rfl
  | d + 1, a, 0 => by
    rw [subNatNat_zero_right, n_mul_zero]
    change Int.negOfNat (a * (d + 1)) = Int.subNatNat 0 (a * (d + 1))
    exact negOfNat_eq_subNatNat (a * (d + 1))
  | d + 1, a, c + 1 => by
    rw [subNatNat_succ, subNatNat_mul_a0 d a c]
    apply subNatNat_eq_of_eq
    rw [n_left_distrib a c 1, n_left_distrib a d 1, n_mul_one]
    rw [n_add_comm (a * d) a, ← n_add_assoc]

private theorem subNatNat_mul_0b : ∀ (d b c : Nat),
    Int.subNatNat 0 (b + 1) * Int.subNatNat c d = Int.subNatNat ((b + 1) * d) ((b + 1) * c)
  | 0, b, c => by
    rw [subNatNat_zero_right, n_mul_zero]
    change Int.negOfNat ((b + 1) * c) = Int.subNatNat 0 ((b + 1) * c)
    exact negOfNat_eq_subNatNat ((b + 1) * c)
  | d + 1, b, 0 => by
    rw [n_mul_zero, subNatNat_zero_right]; rfl
  | d + 1, b, c + 1 => by
    rw [subNatNat_succ, subNatNat_mul_0b d b c]
    apply subNatNat_eq_of_eq
    rw [n_left_distrib (b + 1) d 1, n_left_distrib (b + 1) c 1, n_mul_one]
    rw [n_add_comm ((b + 1) * c) (b + 1), ← n_add_assoc]

private theorem n_add4_swap (p q r s : Nat) : (p + q) + (r + s) = (p + r) + (q + s) := by
  rw [n_add_assoc, n_add_left_comm q r s, ← n_add_assoc]

private theorem subNatNat_mul : ∀ (b a c d : Nat),
    Int.subNatNat a b * Int.subNatNat c d = Int.subNatNat (a * c + b * d) (a * d + b * c)
  | 0, a, c, d => by
    rw [n_zero_mul, n_zero_mul, n_add_zero, n_add_zero]
    exact subNatNat_mul_a0 d a c
  | b + 1, 0, c, d => by
    rw [n_zero_mul, n_zero_mul, n_zero_add, n_zero_add]
    exact subNatNat_mul_0b d b c
  | b + 1, a + 1, c, d => by
    rw [subNatNat_succ, subNatNat_mul b a c d]
    apply subNatNat_eq_of_eq
    rw [n_right_distrib a 1 c, n_right_distrib b 1 d, n_right_distrib a 1 d, n_right_distrib b 1 c]
    rw [n_one_mul, n_one_mul]
    rw [n_add4_swap (a * d) d (b * c) c]
    rw [n_add4_swap (a * c) c (b * d) d]
    rw [n_add_comm (a * d + b * c) (d + c), ← n_add_assoc, n_add_comm d c]

private theorem subNatNat_nonneg_of_le : ∀ (b a : Nat), b ≤ a → Int.NonNeg (Int.subNatNat a b)
  | 0, a, _ => by rw [subNatNat_zero_right]; exact Int.NonNeg.mk a
  | _ + 1, 0, h => nomatch h
  | b + 1, a + 1, h => by
    rw [subNatNat_succ]
    exact subNatNat_nonneg_of_le b a (n_le_of_succ_le_succ h)

-- Zero-axiom `Int` ring axioms via `subNatNat_repr`
private theorem z_sub_eq_add_neg (a b : Int) : a - b = a + (-b) := rfl

private theorem z_add_comm (a b : Int) : a + b = b + a := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, subNatNat_add, subNatNat_add]
  rw [n_add_comm (zPos a), n_add_comm (zNeg a)]

private theorem z_add_assoc (a b c : Int) : a + b + c = a + (b + c) := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, ← subNatNat_repr c]
  rw [subNatNat_add, subNatNat_add, subNatNat_add, subNatNat_add]
  rw [n_add_assoc, n_add_assoc]

private theorem z_add_left_comm (a b c : Int) : a + (b + c) = b + (a + c) := by
  rw [← z_add_assoc, z_add_comm a b, z_add_assoc]

private theorem z_add_zero (a : Int) : a + 0 = a := by
  rw [← subNatNat_repr a]
  change Int.subNatNat (zPos a) (zNeg a) + Int.subNatNat 0 0 = Int.subNatNat (zPos a) (zNeg a)
  rw [subNatNat_add, n_add_zero, n_add_zero]

private theorem z_zero_add (a : Int) : 0 + a = a := by
  rw [z_add_comm, z_add_zero]

private theorem z_add_neg (a : Int) : a + (-a) = 0 := by
  rw [← subNatNat_repr a, subNatNat_neg, subNatNat_add]
  change Int.subNatNat (zPos a + zNeg a) (zNeg a + zPos a) = Int.subNatNat 0 0
  apply subNatNat_eq_of_eq
  rw [n_add_zero, n_zero_add, n_add_comm]

private theorem z_neg_add (a : Int) : (-a) + a = 0 := by
  rw [z_add_comm, z_add_neg]

private theorem z_neg_neg (a : Int) : -(-a) = a := by
  rw [← subNatNat_repr a, subNatNat_neg, subNatNat_neg]

private theorem z_neg_add_distrib (a b : Int) : -(a + b) = -a + -b := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, subNatNat_add, subNatNat_neg,
      subNatNat_neg, subNatNat_neg, subNatNat_add]

private theorem z_mul_comm (a b : Int) : a * b = b * a := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, subNatNat_mul, subNatNat_mul]
  rw [n_mul_comm (zPos a) (zPos b), n_mul_comm (zNeg a) (zNeg b)]
  rw [n_mul_comm (zPos a) (zNeg b), n_mul_comm (zNeg a) (zPos b)]
  rw [n_add_comm (zNeg b * zPos a)]

private theorem z_mul_zero (a : Int) : a * 0 = 0 := by
  rw [← subNatNat_repr a]
  change Int.subNatNat (zPos a) (zNeg a) * Int.subNatNat 0 0 = Int.subNatNat 0 0
  rw [subNatNat_mul, n_mul_zero, n_mul_zero]

private theorem z_zero_mul (a : Int) : 0 * a = 0 := by
  rw [z_mul_comm, z_mul_zero]

private theorem z_mul_one (a : Int) : a * 1 = a := by
  rw [← subNatNat_repr a]
  change Int.subNatNat (zPos a) (zNeg a) * Int.subNatNat 1 0 = Int.subNatNat (zPos a) (zNeg a)
  rw [subNatNat_mul, n_mul_one, n_mul_zero, n_mul_zero, n_mul_one,
      n_add_zero, n_zero_add]

private theorem z_one_mul (a : Int) : 1 * a = a := by
  rw [z_mul_comm, z_mul_one]

private theorem z_mul_neg (a b : Int) : a * (-b) = -(a * b) := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, subNatNat_neg, subNatNat_mul,
      subNatNat_mul, subNatNat_neg]

private theorem z_neg_mul (a b : Int) : (-a) * b = -(a * b) := by
  rw [z_mul_comm, z_mul_neg, z_mul_comm]

private theorem z_mul_add (a b c : Int) : a * (b + c) = a * b + a * c := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, ← subNatNat_repr c]
  rw [subNatNat_add, subNatNat_mul, subNatNat_mul, subNatNat_mul, subNatNat_add]
  rw [n_left_distrib, n_left_distrib, n_left_distrib, n_left_distrib]
  rw [n_add4_swap (zPos a * zPos b), n_add4_swap (zPos a * zNeg b)]

private theorem z_add_mul (a b c : Int) : (a + b) * c = a * c + b * c := by
  rw [z_mul_comm, z_mul_add, z_mul_comm c a, z_mul_comm c b]

private theorem z_mul_assoc (a b c : Int) : a * b * c = a * (b * c) := by
  rw [← subNatNat_repr a, ← subNatNat_repr b, ← subNatNat_repr c]
  rw [subNatNat_mul, subNatNat_mul, subNatNat_mul, subNatNat_mul]
  rw [n_right_distrib, n_right_distrib, n_right_distrib, n_right_distrib]
  rw [n_left_distrib, n_left_distrib, n_left_distrib, n_left_distrib]
  rw [n_mul_assoc (zPos a), n_mul_assoc (zNeg a), n_mul_assoc (zPos a), n_mul_assoc (zNeg a),
      n_mul_assoc (zPos a), n_mul_assoc (zNeg a), n_mul_assoc (zPos a), n_mul_assoc (zNeg a)]
  have h1 (w x y z : Nat) : (w + x) + (y + z) = (w + y) + (z + x) := by
    rw [n_add4_swap, n_add_comm x z]
  rw [h1 (zPos a * (zPos b * zPos c)), h1 (zPos a * (zPos b * zNeg c))]

private theorem z_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← z_mul_assoc, z_mul_comm a b, z_mul_assoc]

private theorem z_mul_sub (a b c : Int) : a * (b - c) = a * b - a * c := by
  rw [z_sub_eq_add_neg, z_mul_add, z_mul_neg]; rfl

private theorem z_sub_mul (a b c : Int) : (a - b) * c = a * c - b * c := by
  rw [z_sub_eq_add_neg, z_add_mul, z_neg_mul]; rfl

private theorem z_sub_self (a : Int) : a - a = 0 := z_add_neg a

private theorem z_sub_zero (a : Int) : a - 0 = a := z_add_zero a

private theorem z_add_sub_cancel (a b : Int) : (a + b) - b = a := by
  rw [z_sub_eq_add_neg, z_add_assoc, z_add_neg, z_add_zero]

private theorem z_sub_add_cancel (a b : Int) : (a - b) + b = a := by
  rw [z_sub_eq_add_neg, z_add_assoc, z_neg_add, z_add_zero]

-- Zero-axiom `Int` order lemmas via `Int.NonNeg` + `subNatNat`
private theorem nonneg_exists {x : Int} (h : Int.NonNeg x) : Exists (fun n : Nat => x = Int.ofNat n) := by
  cases h with
  | mk n => exact Exists.intro n rfl

private theorem z_le_of_sub_nonneg {a b : Int} (h : 0 ≤ b - a) : a ≤ b := by
  have h' : Int.NonNeg ((b - a) - 0) := h
  rw [z_sub_zero] at h'
  exact h'

private theorem z_sub_nonneg_of_le {a b : Int} (h : a ≤ b) : 0 ≤ b - a := by
  show Int.NonNeg ((b - a) - 0)
  rw [z_sub_zero]
  exact h

private theorem z_nonneg_of_ofNat (n : Nat) : 0 ≤ Int.ofNat n := by
  show Int.NonNeg (Int.ofNat n - 0)
  rw [z_sub_zero]
  exact Int.NonNeg.mk n

private theorem z_nonneg_add {a b : Int} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h1 : Int.NonNeg (a - 0) := ha
  have h2 : Int.NonNeg (b - 0) := hb
  rw [z_sub_zero] at h1 h2
  match nonneg_exists h1, nonneg_exists h2 with
  | Exists.intro m hm, Exists.intro n hn =>
    rw [hm, hn]
    exact z_nonneg_of_ofNat (m + n)

private theorem z_nonneg_mul {a b : Int} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h1 : Int.NonNeg (a - 0) := ha
  have h2 : Int.NonNeg (b - 0) := hb
  rw [z_sub_zero] at h1 h2
  match nonneg_exists h1, nonneg_exists h2 with
  | Exists.intro m hm, Exists.intro n hn =>
    rw [hm, hn]
    exact z_nonneg_of_ofNat (m * n)

private theorem z_pos_of_succ (n : Nat) : 0 < Int.ofNat (n + 1) := by
  show Int.NonNeg (Int.ofNat (n + 1) - (0 + 1))
  change Int.NonNeg (Int.subNatNat (n + 1) 1)
  rw [subNatNat_succ, subNatNat_zero_right]
  exact Int.NonNeg.mk n

private theorem z_le_refl (a : Int) : a ≤ a := by
  apply z_le_of_sub_nonneg
  rw [z_sub_self]
  exact z_nonneg_of_ofNat 0

private theorem z_le_trans {a b c : Int} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  have d1 := z_sub_nonneg_of_le h1
  have d2 := z_sub_nonneg_of_le h2
  have hs := z_nonneg_add d1 d2
  have heq : (b - a) + (c - b) = c - a := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_add_comm (b + -a), z_add_assoc,
        ← z_add_assoc (-b) b (-a), z_neg_add, z_zero_add]
    rfl
  rw [heq] at hs
  exact z_le_of_sub_nonneg hs

private theorem z_le_of_lt {a b : Int} (h : a < b) : a ≤ b := by
  have h1 : a ≤ a + 1 := by
    apply z_le_of_sub_nonneg
    rw [z_add_comm, z_add_sub_cancel]
    exact z_nonneg_of_ofNat 1
  exact z_le_trans h1 h

private theorem z_lt_of_le_of_lt {a b c : Int} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  have h1' : a + 1 ≤ b + 1 := by
    apply z_le_of_sub_nonneg
    have heq : (b + 1) - (a + 1) = b - a := by
      rw [z_sub_eq_add_neg, z_neg_add_distrib, z_add_assoc, z_add_left_comm 1 (-a) (-1),
          z_add_neg, z_add_zero]
      rfl
    rw [heq]
    exact z_sub_nonneg_of_le h1
  exact z_le_trans h1' h2

private theorem z_lt_of_lt_of_le {a b c : Int} (h1 : a < b) (h2 : b ≤ c) : a < c :=
  z_le_trans h1 h2

private theorem z_lt_trans {a b c : Int} (h1 : a < b) (h2 : b < c) : a < c :=
  z_lt_of_lt_of_le h1 (z_le_of_lt h2)

private theorem z_add_le_add_left {a b : Int} (h : a ≤ b) (c : Int) : c + a ≤ c + b := by
  apply z_le_of_sub_nonneg
  have heq : (c + b) - (c + a) = b - a := by
    rw [z_sub_eq_add_neg, z_neg_add_distrib, z_add_assoc, z_add_left_comm b (-c) (-a),
        ← z_add_assoc c (-c), z_add_neg, z_zero_add]
    rfl
  rw [heq]
  exact z_sub_nonneg_of_le h

private theorem z_add_le_add_right {a b : Int} (h : a ≤ b) (c : Int) : a + c ≤ b + c := by
  rw [z_add_comm a c, z_add_comm b c]
  exact z_add_le_add_left h c

private theorem z_add_lt_add_left {a b : Int} (h : a < b) (c : Int) : c + a < c + b := by
  show c + a + 1 ≤ c + b
  rw [z_add_assoc]
  exact z_add_le_add_left h c

private theorem z_add_lt_add_right {a b : Int} (h : a < b) (c : Int) : a + c < b + c := by
  rw [z_add_comm a c, z_add_comm b c]
  exact z_add_lt_add_left h c

private theorem z_pos_add_pos {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h1 : 0 + b < a + b := z_add_lt_add_right ha b
  rw [z_zero_add] at h1
  exact z_lt_trans hb h1

private theorem z_pos_of_sub_pos {a b : Int} (h : a < b) : 0 < b - a := by
  have h1 : a + (-a) < b + (-a) := z_add_lt_add_right h (-a)
  rw [z_add_neg] at h1
  exact h1

private theorem z_lt_of_sub_pos {a b : Int} (h : 0 < b - a) : a < b := by
  have h1 : 0 + a < (b - a) + a := z_add_lt_add_right h a
  rw [z_zero_add, z_sub_add_cancel] at h1
  exact h1

private theorem z_pos_mul_pos {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h1 : Int.NonNeg (a - 1) := ha
  have h2 : Int.NonNeg (b - 1) := hb
  match nonneg_exists h1, nonneg_exists h2 with
  | Exists.intro m hm, Exists.intro n hn =>
    have ra : a = Int.ofNat (m + 1) := by
      have t := congrArg (· + 1) hm
      rw [z_sub_add_cancel] at t
      exact t
    have rb : b = Int.ofNat (n + 1) := by
      have t := congrArg (· + 1) hn
      rw [z_sub_add_cancel] at t
      exact t
    rw [ra, rb]
    change 0 < Int.ofNat ((m + 1) * (n + 1))
    have heq : (m + 1) * (n + 1) = (m * n + m + n) + 1 := by
      rw [n_left_distrib, n_right_distrib, n_mul_one, n_one_mul,
          ← n_add_assoc (m * n + n) m 1, n_add_assoc (m * n) n m, n_add_comm n m, ← n_add_assoc]
    rw [heq]
    exact z_pos_of_succ (m * n + m + n)

private theorem z_mul_le_mul_of_nonneg_left {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :
    c * a ≤ c * b := by
  apply z_le_of_sub_nonneg
  rw [← z_mul_sub]
  exact z_nonneg_mul hc (z_sub_nonneg_of_le h)

private theorem z_mul_le_mul_of_nonneg_right {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [z_mul_comm a c, z_mul_comm b c]
  exact z_mul_le_mul_of_nonneg_left h hc

private theorem z_mul_lt_mul_of_pos_left {a b c : Int} (h : a < b) (hc : 0 < c) :
    c * a < c * b := by
  apply z_lt_of_sub_pos
  rw [← z_mul_sub]
  exact z_pos_mul_pos hc (z_pos_of_sub_pos h)

private theorem z_mul_lt_mul_of_pos_right {a b c : Int} (h : a < b) (hc : 0 < c) :
    a * c < b * c := by
  rw [z_mul_comm a c, z_mul_comm b c]
  exact z_mul_lt_mul_of_pos_left h hc

private theorem z_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n => exact z_nonneg_of_ofNat (n * n)
  | negSucc n => exact z_nonneg_of_ofNat ((n + 1) * (n + 1))

private theorem z_sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 :=
  Iff.intro
    (fun h => by
      cases x with
      | ofNat n =>
        cases n with
        | zero => rfl
        | succ k =>
          change Int.ofNat ((k + 1) * (k + 1)) = Int.ofNat 0 at h
          have hn : (k + 1) * (k + 1) = 0 := Int.ofNat.inj h
          rw [n_left_distrib, n_mul_one] at hn
          exact nomatch hn
      | negSucc n =>
        change Int.ofNat ((n + 1) * (n + 1)) = Int.ofNat 0 at h
        have hn : (n + 1) * (n + 1) = 0 := Int.ofNat.inj h
        rw [n_left_distrib, n_mul_one] at hn
        exact nomatch hn)
    (fun h => by rw [h, z_zero_mul])

private theorem z_not_lt_self {a : Int} (h : a < a) : False := by
  have h' : Int.NonNeg (a - (a + 1)) := h
  have heq : a - (a + 1) = Int.negSucc 0 := by
    rw [z_sub_eq_add_neg, z_neg_add_distrib, ← z_add_assoc, z_add_neg, z_zero_add]
    rfl
  rw [heq] at h'
  exact nomatch h'

private theorem z_lt_or_ge (a b : Int) : a < b ∨ b ≤ a := by
  rw [← subNatNat_repr a, ← subNatNat_repr b]
  match n_lt_or_ge (zPos a + zNeg b) (zPos b + zNeg a) with
  | Or.inl h =>
    apply Or.inl
    show Int.NonNeg (Int.subNatNat (zPos b) (zNeg b) - (Int.subNatNat (zPos a) (zNeg a) + Int.subNatNat 1 0))
    rw [subNatNat_add, z_sub_eq_add_neg, subNatNat_neg, subNatNat_add, n_add_zero]
    rw [n_add_comm (zNeg b) (zPos a + 1), n_add_assoc (zPos a) 1 (zNeg b),
        n_add_comm 1 (zNeg b), ← n_add_assoc]
    exact subNatNat_nonneg_of_le _ _ h
  | Or.inr h =>
    apply Or.inr
    show Int.NonNeg (Int.subNatNat (zPos a) (zNeg a) - Int.subNatNat (zPos b) (zNeg b))
    rw [z_sub_eq_add_neg, subNatNat_neg, subNatNat_add, n_add_comm (zNeg a) (zPos b)]
    exact subNatNat_nonneg_of_le _ _ h

private theorem z_le_antisymm {a b : Int} (h1 : a ≤ b) (h2 : b ≤ a) : a = b := by
  match nonneg_exists h1, nonneg_exists h2 with
  | Exists.intro m hm, Exists.intro n hn =>
    cases m with
    | zero =>
      have hb := congrArg (· + a) hm
      rw [z_sub_add_cancel] at hb
      change b = 0 + a at hb
      rw [z_zero_add] at hb
      exact hb.symm
    | succ k =>
      have hneg : a - b = -(b - a) := by
        rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_neg_neg, z_add_comm]
      rw [hm] at hneg
      have hbad : Int.negSucc k = Int.ofNat n := Eq.trans hneg.symm hn
      exact nomatch hbad

private theorem z_lt_of_mul_lt_mul_right {a b c : Int} (h : a * c < b * c) (hc : 0 < c) : a < b := by
  match z_lt_or_ge a b with
  | Or.inl hab => exact hab
  | Or.inr hba =>
    have hle : b * c ≤ a * c := z_mul_le_mul_of_nonneg_right hba (z_le_of_lt hc)
    exact False.elim (z_not_lt_self (z_lt_of_lt_of_le h hle))

private theorem z_eq_of_mul_eq_mul_right {a b c : Int} (h : a * c = b * c) (hc : 0 < c) : a = b := by
  match z_lt_or_ge a b with
  | Or.inl hab =>
    have hlt := z_mul_lt_mul_of_pos_right hab hc
    rw [h] at hlt
    exact False.elim (z_not_lt_self hlt)
  | Or.inr hba =>
    match z_lt_or_ge b a with
    | Or.inl hlt =>
      have hlt' := z_mul_lt_mul_of_pos_right hlt hc
      rw [h] at hlt'
      exact False.elim (z_not_lt_self hlt')
    | Or.inr hab => exact z_le_antisymm hab hba

-- ===========================================================================
-- Fast direct algebraic identity helpers (zero kernel blowup, zero axioms)
-- ===========================================================================

private theorem z_add4_swap (p q r s : Int) : (p + q) + (r + s) = (p + r) + (q + s) := by
  rw [z_add_assoc, z_add_left_comm q r s, ← z_add_assoc]

private theorem z_add4_outer (p q r s : Int) : (p + q) + (r + s) = (p + s) + (q + r) := by
  rw [z_add_comm r s, z_add4_swap]

private theorem z_cancel_cross (a b d : Int) : (a - b) + (b + d) = a + d := by
  rw [z_sub_eq_add_neg, z_add_assoc, ← z_add_assoc (-b) b d, z_neg_add, z_zero_add]

private theorem z_cancel_sub_cross (a b c : Int) : (a + b) - (b + c) = a - c := by
  rw [z_sub_eq_add_neg, z_neg_add_distrib, z_add_assoc, ← z_add_assoc b (-b), z_add_neg, z_zero_add]
  rfl

private theorem z_two_mul (x : Int) : 2 * x = x + x := by
  change (1 + 1) * x = x + x
  rw [z_add_mul, z_one_mul]

private theorem z_four_mul (x : Int) : 4 * x = 2 * (2 * x) := by
  change (2 * 2) * x = 2 * (2 * x)
  exact z_mul_assoc 2 2 x

private theorem z_two_mul_sq (a b : Int) :
    (2 * (a * b)) * (2 * (a * b)) = 4 * ((a * a) * (b * b)) := by
  rw [z_mul_assoc 2 (a * b), z_mul_left_comm (a * b) 2 (a * b), ← z_mul_assoc 2 2]
  change 4 * ((a * b) * (a * b)) = 4 * ((a * a) * (b * b))
  have h : (a * b) * (a * b) = (a * a) * (b * b) := by
    rw [z_mul_assoc a b, z_mul_left_comm b a b, ← z_mul_assoc a a]
  rw [h]

private theorem z_sq_add (a b : Int) : (a + b) * (a + b) = a * a + b * b + 2 * (a * b) := by
  rw [z_add_mul, z_mul_add, z_mul_add, z_mul_comm b a, z_add4_outer, ← z_two_mul]

private theorem z_sq_sub (a b : Int) : (a - b) * (a - b) = a * a + b * b - 2 * (a * b) := by
  rw [z_sub_mul, z_mul_sub, z_mul_sub, z_mul_comm b a,
      z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
      z_neg_add_distrib, z_neg_neg, z_add_comm (-(a * b)) (b * b),
      z_add4_swap, ← z_neg_add_distrib, ← z_two_mul]
  rfl

private theorem z_sq_add_sub_4 (a b : Int) :
    (a + b) * (a + b) - 4 * (a * b) = (a - b) * (a - b) := by
  rw [z_sq_add, z_sq_sub, z_four_mul, z_two_mul (2 * (a * b)),
      z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add_assoc,
      ← z_add_assoc (2 * (a * b)) (-(2 * (a * b))), z_add_neg, z_zero_add]

private theorem z_sq_sub_sub_sq (w s : Int) :
    (w - s) * (w - s) - w * w = s * (s - 2 * w) := by
  rw [z_sq_sub, z_add_comm (w * w) (s * s), z_sub_eq_add_neg, z_sub_eq_add_neg,
      z_add_assoc (s * s + w * w), z_add_comm (-(2 * (w * s))) (-(w * w)),
      z_add_assoc (s * s), ← z_add_assoc (w * w) (-(w * w)), z_add_neg, z_zero_add,
      z_mul_sub, z_mul_comm s (2 * w), z_mul_assoc 2 w s]
  rfl

-- ===========================================================================
-- Core Domain Definitions
-- ===========================================================================

abbrev Vec2 := Int × Int
abbrev Mat2 := (Int × Int) × (Int × Int)

def vadd (a b : Vec2) : Vec2 := (a.1 + b.1, a.2 + b.2)
def vsub (a b : Vec2) : Vec2 := (a.1 - b.1, a.2 - b.2)
def vneg (v : Vec2) : Vec2 := (-v.1, -v.2)
def smul (t : Int) (v : Vec2) : Vec2 := (t * v.1, t * v.2)
def dot2 (a b : Vec2) : Int := a.1 * b.1 + a.2 * b.2
def normSq2 (v : Vec2) : Int := v.1 * v.1 + v.2 * v.2
def cross2 (a b : Vec2) : Int := a.1 * b.2 - a.2 * b.1

def mat2Mul (W : Mat2) (h : Vec2) : Vec2 :=
  (W.1.1 * h.1 + W.1.2 * h.2, W.2.1 * h.1 + W.2.2 * h.2)

def mat2Add (A B : Mat2) : Mat2 :=
  ((A.1.1 + B.1.1, A.1.2 + B.1.2), (A.2.1 + B.2.1, A.2.2 + B.2.2))

def mat2Sub (A B : Mat2) : Mat2 :=
  ((A.1.1 - B.1.1, A.1.2 - B.1.2), (A.2.1 - B.2.1, A.2.2 - B.2.2))

def affine2 (W : Mat2) (b h : Vec2) : Vec2 := vadd (mat2Mul W h) b

-- Scaled 2D orthogonal rotation block R(c, s) = [[c, -s], [s, c]] and transpose R(c, s)^T
def rot (c s : Int) (v : Vec2) : Vec2 := (c * v.1 - s * v.2, s * v.1 + c * v.2)
def rotT (c s : Int) (v : Vec2) : Vec2 := (c * v.1 + s * v.2, c * v.2 - s * v.1)

-- Exact integer composition coefficients: R(c1,s1) R(c2,s2) and R(c1,s1)^T R(c2,s2)
def rotComposeCoeff (c1 s1 c2 s2 : Int) : Int × Int := (c1 * c2 - s1 * s2, s1 * c2 + c1 * s2)
def rotRelCoeff (c1 s1 c2 s2 : Int) : Int × Int := (c1 * c2 + s1 * s2, c1 * s2 - s1 * c2)

-- Exact Pythagorean / Cayley parameterization: (u^2 - v^2)^2 + (2uv)^2 = (u^2 + v^2)^2
def cayleyCos (u v : Int) : Int := u * u - v * v
def cayleySin (u v : Int) : Int := 2 * (u * v)
def cayleyDen (u v : Int) : Int := u * u + v * v

-- Block-diagonal multi-frequency RoPE across arbitrary m 2D pairs
def blockVadd : List Vec2 → List Vec2 → List Vec2
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | u :: us, v :: vs => vadd u v :: blockVadd us vs

def blockVsub : List Vec2 → List Vec2 → List Vec2
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | u :: us, v :: vs => vsub u v :: blockVsub us vs

def blockSmul (t : Int) : List Vec2 → List Vec2
  | List.nil => List.nil
  | v :: vs => smul t v :: blockSmul t vs

def blockMatMul : List Mat2 → List Vec2 → List Vec2
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | W :: Ws, h :: hs => mat2Mul W h :: blockMatMul Ws hs

def blockAffine (Ws : List Mat2) (bs hs : List Vec2) : List Vec2 :=
  blockVadd (blockMatMul Ws hs) bs

def blockRot : List (Int × Int) → List Vec2 → List Vec2
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | th :: ths, v :: vs => rot th.1 th.2 v :: blockRot ths vs

def blockRotT : List (Int × Int) → List Vec2 → List Vec2
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | th :: ths, v :: vs => rotT th.1 th.2 v :: blockRotT ths vs

def blockRelAngles : List (Int × Int) → List (Int × Int) → List (Int × Int)
  | List.nil, _ => List.nil
  | _, List.nil => List.nil
  | t1 :: ts1, t2 :: ts2 => rotRelCoeff t1.1 t1.2 t2.1 t2.2 :: blockRelAngles ts1 ts2

def blockDot : List Vec2 → List Vec2 → Int
  | List.nil, _ => 0
  | _, List.nil => 0
  | u :: us, v :: vs => dot2 u v + blockDot us vs

def blockNormSq : List Vec2 → Int
  | List.nil => 0
  | v :: vs => normSq2 v + blockNormSq vs

def AllScaleSq (dSq : Int) : List (Int × Int) → Prop
  | List.nil => True
  | th :: ths => (th.1 * th.1 + th.2 * th.2 = dSq) ∧ AllScaleSq dSq ths

-- Exact integer powers of 2 and round-to-nearest-even onto the 2Z grid (ULP = 2 at [2^53, 2^54))
def natPow2 : Nat → Nat
  | 0 => 1
  | n + 1 => 2 * natPow2 n

def intPow2 (p : Nat) : Int := Int.ofNat (natPow2 p)

-- Structural halving & parity (pure structural recursion, zero axioms)
def halfNat : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => halfNat n + 1

def oddNat : Nat → Bool
  | 0 => false
  | 1 => true
  | n + 2 => oddNat n

-- Round nonnegative integer onto nearest multiple of 2, ties to even multiple of 4 (IEEE-754 tiesToEven)
def roundNatToEvenGrid (n : Nat) : Nat :=
  let q := halfNat n
  if oddNat n then
    if oddNat q then 2 * (q + 1) else 2 * q
  else n

-- ===========================================================================
-- Section 1: 2D Vector, Matrix & Affine Layer Algebra (12 public theorems)
-- ===========================================================================

theorem normSq2_nonneg (v : Vec2) : 0 ≤ normSq2 v :=
  z_nonneg_add (z_sq_nonneg v.1) (z_sq_nonneg v.2)

theorem dot2_comm (u v : Vec2) : dot2 u v = dot2 v u := by
  dsimp [dot2]
  rw [z_mul_comm u.1 v.1, z_mul_comm u.2 v.2]

theorem dot2_add_left (a b c : Vec2) : dot2 (vadd a b) c = dot2 a c + dot2 b c := by
  dsimp [dot2, vadd]
  rw [z_add_mul, z_add_mul, z_add_assoc, z_add_left_comm (b.1 * c.1) (a.2 * c.2), ← z_add_assoc]

theorem dot2_add_right (a b c : Vec2) : dot2 a (vadd b c) = dot2 a b + dot2 a c := by
  rw [dot2_comm, dot2_add_left, dot2_comm b a, dot2_comm c a]

theorem dot2_smul_left (t : Int) (u v : Vec2) : dot2 (smul t u) v = t * dot2 u v := by
  dsimp [dot2, smul]
  rw [z_mul_add, z_mul_assoc, z_mul_assoc]

theorem normSq2_smul (t : Int) (v : Vec2) : normSq2 (smul t v) = (t * t) * normSq2 v := by
  dsimp [normSq2, smul]
  rw [z_mul_add]
  have h1 (x : Int) : (t * x) * (t * x) = (t * t) * (x * x) := by
    rw [z_mul_assoc t x (t * x), z_mul_left_comm x t x, ← z_mul_assoc t t (x * x)]
  rw [h1 v.1, h1 v.2]

theorem normSq2_add (a b : Vec2) : normSq2 (vadd a b) = normSq2 a + normSq2 b + 2 * dot2 a b := by
  dsimp [normSq2, vadd, dot2]
  rw [z_sq_add, z_sq_add, z_add4_swap, z_add4_swap (a.1 * a.1), ← z_mul_add]

theorem normSq2_sub (a b : Vec2) : normSq2 (vsub a b) = normSq2 a + normSq2 b - 2 * dot2 a b := by
  dsimp [normSq2, vsub, dot2]
  rw [z_sq_sub, z_sq_sub, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
      z_add4_swap, z_add4_swap (a.1 * a.1), ← z_neg_add_distrib, ← z_mul_add]

theorem mat2Mul_add_mat (A B : Mat2) (h : Vec2) :
    mat2Mul (mat2Add A B) h = vadd (mat2Mul A h) (mat2Mul B h) := by
  dsimp [mat2Mul, mat2Add, vadd]
  exact prod_eq
    (by rw [z_add_mul, z_add_mul, z_add4_swap])
    (by rw [z_add_mul, z_add_mul, z_add4_swap])

theorem mat2Mul_sub_mat (A B : Mat2) (h : Vec2) :
    mat2Mul (mat2Sub A B) h = vsub (mat2Mul A h) (mat2Mul B h) := by
  dsimp [mat2Mul, mat2Sub, vsub]
  have hs (p q r s : Int) : (p - q) + (r - s) = (p + r) - (q + s) := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add4_swap]
  exact prod_eq
    (by rw [z_sub_mul, z_sub_mul, hs])
    (by rw [z_sub_mul, z_sub_mul, hs])

theorem mat2Mul_add_vec (W : Mat2) (h1 h2 : Vec2) :
    mat2Mul W (vadd h1 h2) = vadd (mat2Mul W h1) (mat2Mul W h2) := by
  dsimp [mat2Mul, vadd]
  exact prod_eq
    (by rw [z_mul_add, z_mul_add, z_add4_swap])
    (by rw [z_mul_add, z_mul_add, z_add4_swap])

theorem affine2_error_decomp (W Wh : Mat2) (b bh h : Vec2) :
    vsub (affine2 W b h) (affine2 Wh bh h) = vadd (mat2Mul (mat2Sub W Wh) h) (vsub b bh) := by
  rw [mat2Mul_sub_mat]
  dsimp [affine2, vadd, vsub]
  have hs (p q r s : Int) : (p + q) - (r + s) = (p - r) + (q - s) := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add4_swap]
  exact prod_eq (hs _ _ _ _) (hs _ _ _ _)

-- ===========================================================================
-- Section 2: 2D RoPE / Scaled-Orthogonal Rotation & Cayley-Pythagorean Laws (14 public theorems)
-- ===========================================================================

theorem cayley_pythagorean (u v : Int) :
    cayleyCos u v * cayleyCos u v + cayleySin u v * cayleySin u v =
      cayleyDen u v * cayleyDen u v := by
  dsimp [cayleyCos, cayleySin, cayleyDen]
  rw [z_two_mul_sq, ← z_sq_add_sub_4 (u * u) (v * v), z_sub_add_cancel]

theorem cayley_den_nonneg (u v : Int) : 0 ≤ cayleyDen u v :=
  z_nonneg_add (z_sq_nonneg u) (z_sq_nonneg v)

theorem rot_add (c s : Int) (u v : Vec2) :
    rot c s (vadd u v) = vadd (rot c s u) (rot c s v) := by
  dsimp [rot, vadd]
  have hs (p q r s' : Int) : (p + q) - (r + s') = (p - r) + (q - s') := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add4_swap]
  exact prod_eq
    (by rw [z_mul_add, z_mul_add, hs])
    (by rw [z_mul_add, z_mul_add, z_add4_swap])

theorem rot_sub (c s : Int) (u v : Vec2) :
    rot c s (vsub u v) = vsub (rot c s u) (rot c s v) := by
  dsimp [rot, vsub]
  have h1 (p q r s' : Int) : (p - q) - (r - s') = (p - r) - (q - s') := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
        z_sub_eq_add_neg, z_neg_add_distrib, z_neg_add_distrib, z_add4_swap]
  have h2 (p q r s' : Int) : (p - q) + (r - s') = (p + r) - (q + s') := by
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add4_swap]
  exact prod_eq
    (by rw [z_mul_sub, z_mul_sub, h1])
    (by rw [z_mul_sub, z_mul_sub, h2])

theorem rot_smul (c s t : Int) (v : Vec2) : rot c s (smul t v) = smul t (rot c s v) := by
  dsimp [rot, smul]
  exact prod_eq
    (by rw [z_mul_sub, z_mul_left_comm t c v.1, z_mul_left_comm t s v.2])
    (by rw [z_mul_add, z_mul_left_comm t s v.1, z_mul_left_comm t c v.2])

theorem rot_affine2_factorization (c s : Int) (W : Mat2) (b h : Vec2) :
    rot c s (affine2 W b h) = vadd (rot c s (mat2Mul W h)) (rot c s b) :=
  rot_add c s (mat2Mul W h) b

theorem dot2_rot_preserve (c s : Int) (u v : Vec2) :
    dot2 (rot c s u) (rot c s v) = (c * c + s * s) * dot2 u v := by
  dsimp [dot2, rot]
  have expand_sub (a b p q : Int) : (a - b) * (p - q) = (a * p + b * q) - (a * q + b * p) := by
    rw [z_sub_mul, z_mul_sub, z_mul_sub, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
        z_sub_eq_add_neg, z_neg_add_distrib, z_neg_neg, z_neg_add_distrib, z_add4_outer]
  have expand_add (a b p q : Int) : (a + b) * (p + q) = (a * p + b * q) + (a * q + b * p) := by
    rw [z_add_mul, z_mul_add, z_mul_add, z_add4_outer]
  rw [expand_sub, expand_add]
  have h1 : (c * u.1) * (c * v.1) = (c * c) * (u.1 * v.1) := by
    rw [z_mul_assoc c u.1, z_mul_left_comm u.1 c v.1, ← z_mul_assoc]
  have h2 : (s * u.2) * (s * v.2) = (s * s) * (u.2 * v.2) := by
    rw [z_mul_assoc s u.2, z_mul_left_comm u.2 s v.2, ← z_mul_assoc]
  have h3 : (s * u.1) * (s * v.1) = (s * s) * (u.1 * v.1) := by
    rw [z_mul_assoc s u.1, z_mul_left_comm u.1 s v.1, ← z_mul_assoc]
  have h4 : (c * u.2) * (c * v.2) = (c * c) * (u.2 * v.2) := by
    rw [z_mul_assoc c u.2, z_mul_left_comm u.2 c v.2, ← z_mul_assoc]
  have hc1 : (c * u.1) * (s * v.2) = (s * u.1) * (c * v.2) := by
    rw [z_mul_assoc c u.1, z_mul_left_comm u.1 s v.2, ← z_mul_assoc c s,
        z_mul_comm c s, z_mul_assoc s c, z_mul_left_comm c u.1 v.2, ← z_mul_assoc]
  have hc2 : (s * u.2) * (c * v.1) = (c * u.2) * (s * v.1) := by
    rw [z_mul_assoc s u.2, z_mul_left_comm u.2 c v.1, ← z_mul_assoc s c,
        z_mul_comm s c, z_mul_assoc c s, z_mul_left_comm s u.2 v.1, ← z_mul_assoc]
  rw [hc1, hc2, z_add_comm ((s * u.1) * (s * v.1) + (c * u.2) * (c * v.2)),
      z_cancel_cross, h1, h2, h3, h4, z_add4_swap, ← z_add_mul, ← z_add_mul,
      z_add_comm (s * s) (c * c), ← z_mul_add]

theorem normSq2_rot (c s : Int) (v : Vec2) :
    normSq2 (rot c s v) = (c * c + s * s) * normSq2 v :=
  dot2_rot_preserve c s v v

theorem normSq2_rot_pythagorean (c s d : Int) (v : Vec2) (h : c * c + s * s = d * d) :
    normSq2 (rot c s v) = (d * d) * normSq2 v := by
  rw [normSq2_rot, h]

theorem normSq2_rot_cayley (u w : Int) (v : Vec2) :
    normSq2 (rot (cayleyCos u w) (cayleySin u w) v) =
      (cayleyDen u w * cayleyDen u w) * normSq2 v :=
  normSq2_rot_pythagorean (cayleyCos u w) (cayleySin u w) (cayleyDen u w) v (cayley_pythagorean u w)

theorem dot2_rot_pythagorean (c s d : Int) (u v : Vec2) (h : c * c + s * s = d * d) :
    dot2 (rot c s u) (rot c s v) = (d * d) * dot2 u v := by
  rw [dot2_rot_preserve, h]

theorem cross2_rot_preserve (c s : Int) (u v : Vec2) :
    cross2 (rot c s u) (rot c s v) = (c * c + s * s) * cross2 u v := by
  dsimp [cross2, rot]
  have hL : (c * u.1 - s * u.2) * (s * v.1 + c * v.2) =
      ((c * c) * (u.1 * v.2) - (s * s) * (u.2 * v.1)) +
      ((c * s) * (u.1 * v.1) - (c * s) * (u.2 * v.2)) := by
    rw [z_sub_mul, z_mul_add, z_mul_add]
    have e1 : (c * u.1) * (s * v.1) = (c * s) * (u.1 * v.1) := by
      rw [z_mul_assoc c u.1, z_mul_left_comm u.1 s v.1, ← z_mul_assoc]
    have e2 : (c * u.1) * (c * v.2) = (c * c) * (u.1 * v.2) := by
      rw [z_mul_assoc c u.1, z_mul_left_comm u.1 c v.2, ← z_mul_assoc]
    have e3 : (s * u.2) * (s * v.1) = (s * s) * (u.2 * v.1) := by
      rw [z_mul_assoc s u.2, z_mul_left_comm u.2 s v.1, ← z_mul_assoc]
    have e4 : (s * u.2) * (c * v.2) = (c * s) * (u.2 * v.2) := by
      rw [z_mul_assoc s u.2, z_mul_left_comm u.2 c v.2, ← z_mul_assoc, z_mul_comm s c]
    rw [e1, e2, e3, e4]
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib,
        z_add_comm ((c * s) * (u.1 * v.1)), z_add4_swap]
  have hR : (s * u.1 + c * u.2) * (c * v.1 - s * v.2) =
      ((c * c) * (u.2 * v.1) - (s * s) * (u.1 * v.2)) +
      ((c * s) * (u.1 * v.1) - (c * s) * (u.2 * v.2)) := by
    rw [z_add_mul, z_mul_sub, z_mul_sub]
    have e1 : (s * u.1) * (c * v.1) = (c * s) * (u.1 * v.1) := by
      rw [z_mul_assoc s u.1, z_mul_left_comm u.1 c v.1, ← z_mul_assoc, z_mul_comm s c]
    have e2 : (s * u.1) * (s * v.2) = (s * s) * (u.1 * v.2) := by
      rw [z_mul_assoc s u.1, z_mul_left_comm u.1 s v.2, ← z_mul_assoc]
    have e3 : (c * u.2) * (c * v.1) = (c * c) * (u.2 * v.1) := by
      rw [z_mul_assoc c u.2, z_mul_left_comm u.2 c v.1, ← z_mul_assoc]
    have e4 : (c * u.2) * (s * v.2) = (c * s) * (u.2 * v.2) := by
      rw [z_mul_assoc c u.2, z_mul_left_comm u.2 s v.2, ← z_mul_assoc]
    rw [e1, e2, e3, e4]
    rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
        z_add4_swap, z_add_comm ((c * s) * (u.1 * v.1)),
        z_add_comm (-(s * s * (u.1 * v.2))),
        z_add_comm (-(c * s * (u.2 * v.2))) (-(s * s * (u.1 * v.2))), z_add4_swap]
  rw [hL, hR, z_add_comm _ ((c * s) * (u.1 * v.1) - (c * s) * (u.2 * v.2)),
      z_add_comm ((c * c) * (u.2 * v.1) - (s * s) * (u.1 * v.2)),
      z_add_comm ((c * s) * (u.1 * v.1) - (c * s) * (u.2 * v.2)) ((c * c) * (u.1 * v.2) - (s * s) * (u.2 * v.1)),
      z_cancel_sub_cross]
  rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_neg_neg,
      z_add4_swap, z_add_comm (-(s * s * (u.2 * v.1))) ((s * s) * (u.1 * v.2)),
      z_add4_swap, ← z_add_mul, ← z_neg_add_distrib, ← z_add_mul, ← z_sub_eq_add_neg, ← z_mul_sub]

theorem rotT_rot_scale (c s : Int) (v : Vec2) :
    rotT c s (rot c s v) = smul (c * c + s * s) v := by
  dsimp [rotT, rot, smul]
  exact prod_eq
    (by rw [z_mul_sub, z_mul_add, ← z_mul_assoc c c, ← z_mul_assoc c s, ← z_mul_assoc s s,
            ← z_mul_assoc s c, z_mul_comm s c, z_add_comm ((s * s) * v.1),
            z_cancel_cross, ← z_add_mul])
    (by rw [z_mul_add, z_mul_sub, ← z_mul_assoc c s, ← z_mul_assoc c c, ← z_mul_assoc s c,
            ← z_mul_assoc s s, z_mul_comm s c, z_sub_eq_add_neg, z_sub_eq_add_neg,
            z_neg_add_distrib, z_neg_neg, z_add4_swap, z_add_neg, z_zero_add, ← z_add_mul])

theorem rot_rotT_scale (c s : Int) (v : Vec2) :
    rot c s (rotT c s v) = smul (c * c + s * s) v := by
  dsimp [rot, rotT, smul]
  exact prod_eq
    (by rw [z_mul_add, z_mul_sub, ← z_mul_assoc c c, ← z_mul_assoc c s, ← z_mul_assoc s c,
            ← z_mul_assoc s s, z_mul_comm s c, z_sub_eq_add_neg, z_sub_eq_add_neg,
            z_neg_add_distrib, z_neg_neg, z_add_assoc, ← z_add_assoc ((c * s) * v.2) (-((c * s) * v.2)),
            z_add_neg, z_zero_add, ← z_add_mul])
    (by rw [z_mul_add, z_mul_sub, ← z_mul_assoc s c, ← z_mul_assoc s s, ← z_mul_assoc c c,
            ← z_mul_assoc c s, z_mul_comm s c, z_add_comm ((c * s) * v.1),
            z_sub_eq_add_neg, z_add_assoc, z_add_left_comm ((c * s) * v.1) ((c * c) * v.2),
            z_add_neg, z_add_zero, z_add_comm ((s * s) * v.2), ← z_add_mul])

-- ===========================================================================
-- Section 3: Exact Relative-Position Group Law & Adjoint Separation (9 public theorems)
-- ===========================================================================

theorem rot_compose (c1 s1 c2 s2 : Int) (v : Vec2) :
    rot c1 s1 (rot c2 s2 v) =
      rot (rotComposeCoeff c1 s1 c2 s2).1 (rotComposeCoeff c1 s1 c2 s2).2 v := by
  dsimp [rot, rotComposeCoeff]
  exact prod_eq
    (by rw [z_mul_sub, z_mul_add, z_sub_mul, z_add_mul,
            ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc,
            z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
            z_neg_add_distrib, z_neg_add_distrib, z_add4_swap, z_add_comm (-(c1 * s2 * v.2))])
    (by rw [z_mul_sub, z_mul_add, z_add_mul, z_sub_mul,
            ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc,
            z_sub_eq_add_neg, z_sub_eq_add_neg, z_add4_swap, z_add_comm (-(s1 * s2 * v.2))])

theorem rotT_rot_rel (c1 s1 c2 s2 : Int) (v : Vec2) :
    rotT c1 s1 (rot c2 s2 v) =
      rot (rotRelCoeff c1 s1 c2 s2).1 (rotRelCoeff c1 s1 c2 s2).2 v := by
  dsimp [rotT, rot, rotRelCoeff]
  exact prod_eq
    (by rw [z_mul_sub, z_mul_add, z_add_mul, z_sub_mul,
            ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc,
            z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
            z_neg_add_distrib, z_neg_neg, z_add4_swap, z_add_comm (-(c1 * s2 * v.2))])
    (by rw [z_mul_add, z_mul_sub, z_sub_mul, z_add_mul,
            ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc, ← z_mul_assoc,
            z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
            z_neg_add_distrib, z_neg_neg, z_add4_swap])

theorem rotRelCoeff_scale_mul (c1 s1 c2 s2 : Int) :
    normSq2 (rotRelCoeff c1 s1 c2 s2) = (c1 * c1 + s1 * s1) * (c2 * c2 + s2 * s2) := by
  have h := normSq2_rot c1 (-s1) (c2, s2)
  dsimp [normSq2, rot, rotRelCoeff] at h ⊢
  rw [z_neg_mul, z_neg_mul, z_mul_neg] at h
  have h1 : c1 * c2 - -(s1 * s2) = c1 * c2 + s1 * s2 := by
    rw [z_sub_eq_add_neg, z_neg_neg]
  have h2 : -(s1 * c2) + c1 * s2 = c1 * s2 - s1 * c2 := by
    rw [z_add_comm, z_sub_eq_add_neg]
  have h3 : -((-s1) * s1) = s1 * s1 := by
    rw [z_neg_mul, z_neg_neg]
  rw [h1, h2, h3] at h
  exact h

theorem rotComposeCoeff_scale_mul (c1 s1 c2 s2 : Int) :
    normSq2 (rotComposeCoeff c1 s1 c2 s2) = (c1 * c1 + s1 * s1) * (c2 * c2 + s2 * s2) := by
  have h := normSq2_rot c1 s1 (c2, s2)
  dsimp [normSq2, rot, rotComposeCoeff] at h ⊢
  exact h

theorem dot2_rot_adjoint (c s : Int) (u w : Vec2) :
    dot2 (rot c s u) w = dot2 u (rotT c s w) := by
  dsimp [dot2, rot, rotT]
  rw [z_sub_mul, z_add_mul, z_mul_add, z_mul_sub]
  rw [z_mul_assoc c u.1 w.1, z_mul_left_comm c u.1 w.1,
      z_mul_assoc s u.2 w.1, z_mul_left_comm s u.2 w.1,
      z_mul_assoc s u.1 w.2, z_mul_left_comm s u.1 w.2,
      z_mul_assoc c u.2 w.2, z_mul_left_comm c u.2 w.2]
  rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_add4_swap, z_add_comm (-(u.2 * (s * w.1)))]

theorem attn_logit_rel_pos_right (c1 s1 c2 s2 : Int) (q k : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 k) =
      dot2 q (rot (rotRelCoeff c1 s1 c2 s2).1 (rotRelCoeff c1 s1 c2 s2).2 k) := by
  rw [dot2_rot_adjoint, rotT_rot_rel]

theorem attn_logit_rel_pos_left (c1 s1 c2 s2 : Int) (q k : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 k) =
      dot2 (rot (rotRelCoeff c2 s2 c1 s1).1 (rotRelCoeff c2 s2 c1 s1).2 q) k := by
  rw [dot2_comm, dot2_rot_adjoint, rotT_rot_rel, dot2_comm]

theorem attn_logit_affine_split (c1 s1 c2 s2 : Int) (q : Vec2) (W : Mat2) (b h : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 (affine2 W b h)) =
      dot2 (rot c1 s1 q) (rot c2 s2 (mat2Mul W h)) +
      dot2 (rot (rotRelCoeff c2 s2 c1 s1).1 (rotRelCoeff c2 s2 c1 s1).2 q) b := by
  rw [rot_affine2_factorization, dot2_add_right, attn_logit_rel_pos_left c1 s1 c2 s2 q b]

theorem attn_logit_same_pos_cancel (c s : Int) (q b : Vec2) :
    dot2 (rot c s q) (rot c s b) = (c * c + s * s) * dot2 q b :=
  dot2_rot_preserve c s q b

-- ===========================================================================
-- Section 4: Exact Block-Diagonal Extension Across Arbitrary m 2D RoPE Pairs (10 public theorems)
-- ===========================================================================

theorem blockRot_length : ∀ (ths : List (Int × Int)) (vs : List Vec2),
    ths.length = vs.length → (blockRot ths vs).length = vs.length
  | List.nil, List.nil, _ => rfl
  | _ :: ths, _ :: vs, h =>
    congrArg Nat.succ (blockRot_length ths vs (Nat.succ.inj h))
  | List.nil, _ :: _, h => nomatch h
  | _ :: _, List.nil, h => nomatch h

theorem blockRot_vadd : ∀ (ths : List (Int × Int)) (us vs : List Vec2),
    blockRot ths (blockVadd us vs) = blockVadd (blockRot ths us) (blockRot ths vs)
  | List.nil, _, _ => rfl
  | _ :: _, List.nil, _ => rfl
  | _ :: _, _ :: _, List.nil => rfl
  | th :: ths, u :: us, v :: vs => by
    dsimp [blockVadd, blockRot]
    rw [rot_add, blockRot_vadd ths us vs]

theorem blockRot_vsub : ∀ (ths : List (Int × Int)) (us vs : List Vec2),
    blockRot ths (blockVsub us vs) = blockVsub (blockRot ths us) (blockRot ths vs)
  | List.nil, _, _ => rfl
  | _ :: _, List.nil, _ => rfl
  | _ :: _, _ :: _, List.nil => rfl
  | th :: ths, u :: us, v :: vs => by
    dsimp [blockVsub, blockRot]
    rw [rot_sub, blockRot_vsub ths us vs]

theorem blockRot_smul (t : Int) : ∀ (ths : List (Int × Int)) (vs : List Vec2),
    blockRot ths (blockSmul t vs) = blockSmul t (blockRot ths vs)
  | List.nil, _ => rfl
  | _ :: _, List.nil => rfl
  | th :: ths, v :: vs => by
    dsimp [blockSmul, blockRot]
    rw [rot_smul, blockRot_smul t ths vs]

theorem blockRot_affine_factorization (ths : List (Int × Int))
    (Ws : List Mat2) (bs hs : List Vec2) :
    blockRot ths (blockAffine Ws bs hs) =
      blockVadd (blockRot ths (blockMatMul Ws hs)) (blockRot ths bs) :=
  blockRot_vadd ths (blockMatMul Ws hs) bs

theorem blockNormSq_nonneg : ∀ vs : List Vec2, 0 ≤ blockNormSq vs
  | List.nil => z_nonneg_of_ofNat 0
  | v :: vs => z_nonneg_add (normSq2_nonneg v) (blockNormSq_nonneg vs)

theorem blockDot_add_right : ∀ (qs us vs : List Vec2),
    us.length = vs.length →
      blockDot qs (blockVadd us vs) = blockDot qs us + blockDot qs vs
  | List.nil, List.nil, List.nil, _ => rfl
  | List.nil, _ :: _, _ :: _, _ => rfl
  | _ :: _, List.nil, List.nil, _ => rfl
  | q :: qs, u :: us, v :: vs, h => by
    dsimp [blockVadd, blockDot]
    rw [dot2_add_right, blockDot_add_right qs us vs (Nat.succ.inj h), z_add4_swap]
  | _, List.nil, _ :: _, h => nomatch h
  | _, _ :: _, List.nil, h => nomatch h

theorem blockNormSq_rot_uniform (dSq : Int) :
    ∀ (ths : List (Int × Int)) (vs : List Vec2),
      ths.length = vs.length → AllScaleSq dSq ths →
        blockNormSq (blockRot ths vs) = dSq * blockNormSq vs
  | List.nil, List.nil, _, _ => by dsimp [blockRot, blockNormSq]; rw [z_mul_zero]
  | th :: ths, v :: vs, hLen, hScale => by
    dsimp [blockRot, blockNormSq]
    rw [normSq2_rot, hScale.1,
        blockNormSq_rot_uniform dSq ths vs (Nat.succ.inj hLen) hScale.2, z_mul_add]
  | List.nil, _ :: _, hLen, _ => nomatch hLen
  | _ :: _, List.nil, hLen, _ => nomatch hLen

theorem blockDot_rot_uniform (dSq : Int) :
    ∀ (ths : List (Int × Int)) (us vs : List Vec2),
      ths.length = us.length → ths.length = vs.length → AllScaleSq dSq ths →
        blockDot (blockRot ths us) (blockRot ths vs) = dSq * blockDot us vs
  | List.nil, List.nil, List.nil, _, _, _ => by dsimp [blockRot, blockDot]; rw [z_mul_zero]
  | th :: ths, u :: us, v :: vs, hU, hV, hScale => by
    dsimp [blockRot, blockDot]
    rw [dot2_rot_preserve, hScale.1,
        blockDot_rot_uniform dSq ths us vs (Nat.succ.inj hU) (Nat.succ.inj hV) hScale.2, z_mul_add]
  | List.nil, _ :: _, _, hU, _, _ => nomatch hU
  | _ :: _, List.nil, _, hU, _, _ => nomatch hU
  | List.nil, List.nil, _ :: _, _, hV, _ => nomatch hV
  | _ :: _, _ :: _, List.nil, _, hV, _ => nomatch hV

private theorem blockDot_rot_rel_pos :
    ∀ (thQ thK : List (Int × Int)) (qs bs : List Vec2),
      thQ.length = qs.length → thK.length = bs.length → qs.length = bs.length →
        blockDot (blockRot thQ qs) (blockRot thK bs) =
          blockDot (blockRot (blockRelAngles thK thQ) qs) bs
  | List.nil, List.nil, List.nil, List.nil, _, _, _ => rfl
  | tq :: thQ, tk :: thK, q :: qs, b :: bs, hQ, hK, hQB => by
    dsimp [blockRot, blockRelAngles, blockDot]
    rw [attn_logit_rel_pos_left,
        blockDot_rot_rel_pos thQ thK qs bs (Nat.succ.inj hQ) (Nat.succ.inj hK) (Nat.succ.inj hQB)]
  | List.nil, _, _ :: _, _, hQ, _, _ => nomatch hQ
  | _ :: _, _, List.nil, _, hQ, _, _ => nomatch hQ
  | _, List.nil, _, _ :: _, _, hK, _ => nomatch hK
  | _, _ :: _, _, List.nil, _, hK, _ => nomatch hK
  | List.nil, _ :: _, List.nil, _ :: _, _, _, hQB => nomatch hQB
  | _ :: _, List.nil, _ :: _, List.nil, _, _, hQB => nomatch hQB

theorem blockAttn_rel_pos_split (thQ thK : List (Int × Int))
    (qs : List Vec2) (Ws : List Mat2) (bs hs : List Vec2)
    (hQ : thQ.length = qs.length)
    (hK : thK.length = (blockMatMul Ws hs).length)
    (hB : (blockMatMul Ws hs).length = bs.length)
    (hQB : qs.length = bs.length) :
    blockDot (blockRot thQ qs) (blockRot thK (blockAffine Ws bs hs)) =
      blockDot (blockRot thQ qs) (blockRot thK (blockMatMul Ws hs)) +
      blockDot (blockRot (blockRelAngles thK thQ) qs) bs := by
  rw [blockRot_affine_factorization]
  have hL1 : (blockRot thK (blockMatMul Ws hs)).length = (blockMatMul Ws hs).length :=
    blockRot_length thK (blockMatMul Ws hs) hK
  have hK2 : thK.length = bs.length := Eq.trans hK hB
  have hL2 : (blockRot thK bs).length = bs.length := blockRot_length thK bs hK2
  have hLen : (blockRot thK (blockMatMul Ws hs)).length = (blockRot thK bs).length :=
    Eq.trans hL1 (Eq.trans hB hL2.symm)
  rw [blockDot_add_right _ _ _ hLen, blockDot_rot_rel_pos thQ thK qs bs hQ hK2 hQB]

-- ===========================================================================
-- Section 5: Exact Quantization Error Decomposition — Folded vs Factored-Pinned Bias (10 public theorems)
-- ===========================================================================

theorem quant_rot_error_decomp (c s : Int) (W Wh : Mat2) (b bh h : Vec2) :
    vsub (rot c s (affine2 W b h)) (rot c s (affine2 Wh bh h)) =
      vadd (rot c s (mat2Mul (mat2Sub W Wh) h)) (rot c s (vsub b bh)) := by
  rw [← rot_sub, affine2_error_decomp, rot_add]

theorem quant_rot_error_normSq (c s : Int) (W Wh : Mat2) (b bh h : Vec2) :
    normSq2 (vsub (rot c s (affine2 W b h)) (rot c s (affine2 Wh bh h))) =
      (c * c + s * s) * normSq2 (vadd (mat2Mul (mat2Sub W Wh) h) (vsub b bh)) := by
  rw [← rot_sub, affine2_error_decomp, normSq2_rot]

theorem pinned_bias_rot_error_exact (c s : Int) (W Wh : Mat2) (b h : Vec2) :
    vsub (rot c s (affine2 W b h)) (rot c s (affine2 Wh b h)) =
      rot c s (mat2Mul (mat2Sub W Wh) h) := by
  rw [quant_rot_error_decomp]
  have hz : vsub b b = (0, 0) := by
    dsimp [vsub]
    exact prod_eq (z_sub_self b.1) (z_sub_self b.2)
  rw [hz]
  dsimp [rot, vadd]
  exact prod_eq
    (by rw [z_mul_zero, z_mul_zero, z_sub_self, z_add_zero])
    (by rw [z_mul_zero, z_mul_zero, z_add_zero, z_add_zero])

theorem pinned_bias_rot_error_normSq (c s d : Int) (W Wh : Mat2) (b h : Vec2)
    (hd : c * c + s * s = d * d) :
    normSq2 (vsub (rot c s (affine2 W b h)) (rot c s (affine2 Wh b h))) =
      (d * d) * normSq2 (mat2Mul (mat2Sub W Wh) h) := by
  rw [pinned_bias_rot_error_exact, normSq2_rot_pythagorean c s d _ hd]

theorem quant_logit_error_decomp (c1 s1 c2 s2 : Int) (q : Vec2)
    (W Wh : Mat2) (b bh h : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 (affine2 W b h)) -
      dot2 (rot c1 s1 q) (rot c2 s2 (affine2 Wh bh h)) =
      dot2 (rot c1 s1 q) (rot c2 s2 (mat2Mul (mat2Sub W Wh) h)) +
      dot2 (rot (rotRelCoeff c2 s2 c1 s1).1 (rotRelCoeff c2 s2 c1 s1).2 q) (vsub b bh) := by
  have hsub : ∀ u a1 a2 : Vec2, dot2 u a1 - dot2 u a2 = dot2 u (vsub a1 a2) := by
    intro u a1 a2
    dsimp [dot2, vsub]
    rw [z_mul_sub, z_mul_sub, z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg,
        z_neg_add_distrib, z_add4_swap]
  rw [hsub, quant_rot_error_decomp, dot2_add_right, attn_logit_rel_pos_left c1 s1 c2 s2 q (vsub b bh)]

theorem pinned_bias_logit_error_exact (c1 s1 c2 s2 : Int) (q : Vec2)
    (W Wh : Mat2) (b h : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 (affine2 W b h)) -
      dot2 (rot c1 s1 q) (rot c2 s2 (affine2 Wh b h)) =
      dot2 (rot c1 s1 q) (rot c2 s2 (mat2Mul (mat2Sub W Wh) h)) := by
  rw [quant_logit_error_decomp]
  have hz : vsub b b = (0, 0) := by
    dsimp [vsub]
    exact prod_eq (z_sub_self b.1) (z_sub_self b.2)
  rw [hz]
  dsimp [dot2]
  rw [z_mul_zero, z_mul_zero, z_add_zero, z_add_zero]

private theorem blockVsub_vadd_decomp : ∀ (u1 u2 b1 b2 : List Vec2),
    blockVsub (blockVadd u1 b1) (blockVadd u2 b2) =
      blockVadd (blockVsub u1 u2) (blockVsub b1 b2)
  | List.nil, _, _, _ => rfl
  | _ :: _, List.nil, List.nil, _ => rfl
  | _ :: _, List.nil, _ :: _, _ => rfl
  | _ :: _, _ :: _, List.nil, _ => rfl
  | _ :: _, _ :: _, _ :: _, List.nil => rfl
  | a :: u1, c :: u2, x :: b1, y :: b2 => by
    dsimp [blockVadd, blockVsub, vadd, vsub]
    have hs (p q r s : Int) : (p + q) - (r + s) = (p - r) + (q - s) := by
      rw [z_sub_eq_add_neg, z_sub_eq_add_neg, z_sub_eq_add_neg, z_neg_add_distrib, z_add4_swap]
    have hhead : ((a.1 + x.1) - (c.1 + y.1), (a.2 + x.2) - (c.2 + y.2)) =
        ((a.1 - c.1) + (x.1 - y.1), (a.2 - c.2) + (x.2 - y.2)) :=
      prod_eq (hs a.1 x.1 c.1 y.1) (hs a.2 x.2 c.2 y.2)
    rw [hhead, blockVsub_vadd_decomp u1 u2 b1 b2]

theorem block_quant_error_decomp (ths : List (Int × Int))
    (Ws Whs : List Mat2) (bs bhs hs : List Vec2) :
    blockVsub (blockRot ths (blockAffine Ws bs hs))
              (blockRot ths (blockAffine Whs bhs hs)) =
      blockVadd (blockRot ths (blockVsub (blockMatMul Ws hs) (blockMatMul Whs hs)))
                (blockRot ths (blockVsub bs bhs)) := by
  dsimp [blockAffine]
  rw [← blockRot_vsub, blockVsub_vadd_decomp, blockRot_vadd]

private theorem block_vadd_self_sub_cancel : ∀ (us bs : List Vec2),
    us.length = bs.length → blockVadd us (blockVsub bs bs) = us
  | List.nil, List.nil, _ => rfl
  | u :: us, b :: bs, h => by
    dsimp [blockVsub, blockVadd, vsub, vadd]
    have hhead : (u.1 + (b.1 - b.1), u.2 + (b.2 - b.2)) = u := by
      rw [z_sub_self, z_sub_self, z_add_zero, z_add_zero]
    rw [hhead, block_vadd_self_sub_cancel us bs (Nat.succ.inj h)]
  | List.nil, _ :: _, h => nomatch h
  | _ :: _, List.nil, h => nomatch h

theorem block_pinned_bias_error_vanishes (ths : List (Int × Int))
    (Ws Whs : List Mat2) (bs hs : List Vec2)
    (hL1 : (blockMatMul Ws hs).length = bs.length)
    (hL2 : (blockMatMul Whs hs).length = bs.length) :
    blockVsub (blockRot ths (blockAffine Ws bs hs))
              (blockRot ths (blockAffine Whs bs hs)) =
      blockRot ths (blockVsub (blockMatMul Ws hs) (blockMatMul Whs hs)) := by
  rw [block_quant_error_decomp, ← blockRot_vadd]
  have hSubLen : ∀ (xs ys : List Vec2), xs.length = ys.length → (blockVsub xs ys).length = ys.length := by
    intro xs
    induction xs with
    | nil =>
      intro ys h
      cases ys with
      | nil => rfl
      | cons _ _ => exact nomatch h
    | cons _ xs ih =>
      intro ys h
      cases ys with
      | nil => exact nomatch h
      | cons _ ys => exact congrArg Nat.succ (ih ys (Nat.succ.inj h))
  have hEq : (blockMatMul Ws hs).length = (blockMatMul Whs hs).length := Eq.trans hL1 hL2.symm
  have hLen : (blockVsub (blockMatMul Ws hs) (blockMatMul Whs hs)).length = bs.length :=
    Eq.trans (hSubLen _ _ hEq) hL2
  rw [block_vadd_self_sub_cancel _ _ hLen]

theorem aligned_bias_error_strictly_inflates_normSq (ew eb : Vec2)
    (hAlign : 0 ≤ dot2 ew eb) (hPos : 0 < normSq2 eb) :
    normSq2 ew < normSq2 (vadd ew eb) := by
  rw [normSq2_add]
  have h2 : 0 ≤ 2 * dot2 ew eb := z_mul_le_mul_of_nonneg_left hAlign (z_nonneg_of_ofNat 2)
  have hsum : 0 < normSq2 eb + 2 * dot2 ew eb := by
    have t1 : normSq2 eb + 0 ≤ normSq2 eb + 2 * dot2 ew eb := z_add_le_add_left h2 (normSq2 eb)
    rw [z_add_zero] at t1
    exact z_lt_of_lt_of_le hPos t1
  rw [z_add_assoc]
  have t2 := z_add_lt_add_left hsum (normSq2 ew)
  rw [z_add_zero] at t2
  exact t2

theorem orthogonal_bias_error_pythagorean_strict (ew eb : Vec2)
    (hOrth : dot2 ew eb = 0) (hPos : 0 < normSq2 eb) :
    normSq2 ew < normSq2 (vadd ew eb) :=
  aligned_bias_error_strictly_inflates_normSq ew eb (by rw [hOrth]; exact z_le_refl 0) hPos

-- ===========================================================================
-- Section 6: Dynamic-Range kappa-Inflation, Step Shrinkage & Weight Collapse (9 public theorems)
-- ===========================================================================

theorem folded_min_step_strict_of_tight_pinned (aw ab qmax dp df : Int)
    (hq : 0 < qmax) (hTight : dp * qmax < aw + ab) (hFoldCovers : aw + ab ≤ df * qmax) :
    dp < df :=
  z_lt_of_mul_lt_mul_right (z_lt_of_lt_of_le hTight hFoldCovers) hq

theorem exact_kappa_step_identity (aw ab dp df qmax : Int)
    (hq : 0 < qmax) (hPin : dp * qmax = aw) (hFold : df * qmax = aw + ab) :
    df * aw = dp * (aw + ab) := by
  apply z_eq_of_mul_eq_mul_right _ hq
  rw [z_mul_assoc df aw qmax, z_mul_comm aw qmax, ← z_mul_assoc df qmax aw, hFold]
  rw [z_mul_assoc dp (aw + ab) qmax, z_mul_comm (aw + ab) qmax, ← z_mul_assoc dp qmax (aw + ab), hPin]
  rw [z_mul_comm]

theorem exact_kappa_mse_quadratic_inflation (aw ab dp df qmax : Int)
    (hq : 0 < qmax) (hPin : dp * qmax = aw) (hFold : df * qmax = aw + ab) :
    (df * df) * (aw * aw) = (dp * dp) * ((aw + ab) * (aw + ab)) := by
  have hk := exact_kappa_step_identity aw ab dp df qmax hq hPin hFold
  have hsq (x y : Int) : (x * x) * (y * y) = (x * y) * (x * y) := by
    rw [z_mul_assoc x x (y * y), z_mul_left_comm x y y, ← z_mul_assoc]
  rw [hsq df aw, hsq dp (aw + ab), hk]

theorem exact_kappa_strict_mse_reduction (aw ab dp df qmax : Int)
    (hq : 0 < qmax) (haw : 0 < aw) (hab : 0 < ab)
    (hPin : dp * qmax = aw) (hFold : df * qmax = aw + ab) :
    dp * dp < df * df := by
  have hlt1 : dp * qmax < df * qmax := by
    rw [hPin, hFold]
    have h := z_add_lt_add_left hab aw
    rw [z_add_zero] at h
    exact h
  have hdp_lt : dp < df := z_lt_of_mul_lt_mul_right hlt1 hq
  have hdp_pos : 0 < dp := by
    apply z_lt_of_mul_lt_mul_right _ hq
    rw [z_zero_mul, hPin]
    exact haw
  have hdf_pos : 0 < df := z_lt_trans hdp_pos hdp_lt
  have t1 : dp * dp < df * dp := z_mul_lt_mul_of_pos_right hdp_lt hdp_pos
  have t2 : df * dp < df * df := z_mul_lt_mul_of_pos_left hdp_lt hdf_pos
  exact z_lt_trans t1 t2

theorem half_step_error_envelope_shrinks (ew_pin dp df : Int)
    (hPinBound : 4 * (ew_pin * ew_pin) ≤ dp * dp) (hDpNonneg : 0 ≤ dp) (hStepLt : dp < df) :
    4 * (ew_pin * ew_pin) < df * df := by
  have hdf_pos : 0 < df := z_lt_of_le_of_lt hDpNonneg hStepLt
  have t1 : dp * dp ≤ df * dp := z_mul_le_mul_of_nonneg_right (z_le_of_lt hStepLt) hDpNonneg
  have t2 : df * dp < df * df := z_mul_lt_mul_of_pos_left hStepLt hdf_pos
  exact z_lt_of_le_of_lt (z_le_trans hPinBound t1) t2

theorem folded_weight_collapse_unit_grid (w step : Int)
    (hw : 0 < w) (hCollapse : 2 * w < step) :
    w * w < (w - step) * (w - step) := by
  apply z_lt_of_sub_pos
  rw [z_sq_sub_sub_sq]
  have h2w : 0 < 2 * w := z_pos_mul_pos (z_pos_of_succ 1) hw
  exact z_pos_mul_pos (z_lt_trans h2w hCollapse) (z_pos_of_sub_pos hCollapse)

theorem quant_step_grid_zero_collapse_all_nonzero_k (w step k : Int)
    (hw : 0 < w) (hStep : 2 * w < step) (hk : k ≠ 0) :
    w * w < (w - k * step) * (w - k * step) := by
  have h2w_pos : 0 < 2 * w := z_pos_mul_pos (z_pos_of_succ 1) hw
  have hStep_pos : 0 < step := z_lt_trans h2w_pos hStep
  match z_lt_or_ge 0 k with
  | Or.inl hkPos =>
    have hk1 : 1 ≤ k := hkPos
    have hks : step ≤ k * step := by
      have t := z_mul_le_mul_of_nonneg_right hk1 (z_le_of_lt hStep_pos)
      rw [z_one_mul] at t
      exact t
    exact folded_weight_collapse_unit_grid w (k * step) hw (z_lt_of_lt_of_le hStep hks)
  | Or.inr hkLe =>
    have hkNeg : k < 0 := by
      match z_lt_or_ge k 0 with
      | Or.inl h => exact h
      | Or.inr h0 => exact False.elim (hk (z_le_antisymm hkLe h0))
    have hksNeg : k * step < 0 := by
      have t := z_mul_lt_mul_of_pos_right hkNeg hStep_pos
      rw [z_zero_mul] at t
      exact t
    have hNegKsPos : 0 < -(k * step) := by
      have t := z_pos_of_sub_pos hksNeg
      rw [z_sub_eq_add_neg, z_zero_add] at t
      exact t
    apply z_lt_of_sub_pos
    have hid : (w - k * step) * (w - k * step) - w * w = (-(k * step)) * (2 * w + -(k * step)) := by
      rw [z_sq_sub_sub_sq, z_neg_mul, z_mul_add, z_mul_neg, z_neg_add_distrib, z_neg_neg,
          z_add_comm, z_mul_sub]
      rfl
    rw [hid]
    exact z_pos_mul_pos hNegKsPos (z_pos_add_pos h2w_pos hNegKsPos)

theorem bias_ratio_r_forces_step_exceeds_2w (w r qmax df : Int)
    (hw : 0 < w) (hq : 0 < qmax) (hr : 2 * qmax ≤ r) (hCover : w + r * w ≤ df * qmax) :
    2 * w < df := by
  apply z_lt_of_mul_lt_mul_right _ hq
  have h1 : (2 * w) * qmax = (2 * qmax) * w := by
    rw [z_mul_assoc, z_mul_comm w qmax, ← z_mul_assoc]
  have h2 : (2 * qmax) * w ≤ r * w := z_mul_le_mul_of_nonneg_right hr (z_le_of_lt hw)
  have h3 : r * w < w + r * w := by
    have t := z_add_lt_add_right hw (r * w)
    rw [z_zero_add] at t
    exact t
  rw [h1]
  exact z_lt_of_lt_of_le (z_lt_of_le_of_lt h2 h3) hCover

theorem bias_ratio_r_forces_complete_weight_collapse (w r qmax df k : Int)
    (hw : 0 < w) (hq : 0 < qmax) (hr : 2 * qmax ≤ r)
    (hCover : w + r * w ≤ df * qmax) (hk : k ≠ 0) :
    w * w < (w - k * df) * (w - k * df) :=
  quant_step_grid_zero_collapse_all_nonzero_k w df k hw
    (bias_ratio_r_forces_step_exceeds_2w w r qmax df hw hq hr hCover) hk

-- ===========================================================================
-- Section 7: Exact Cauchy-Schwarz Sharp Bound & Equality Attainment (9 public theorems)
-- ===========================================================================

theorem lagrange_identity_2d (u v : Vec2) :
    normSq2 u * normSq2 v - dot2 u v * dot2 u v = cross2 u v * cross2 u v := by
  dsimp [normSq2, dot2, cross2]
  have hsq (a b : Int) : (a * a) * (b * b) = (a * b) * (a * b) := by
    rw [z_mul_assoc a a, z_mul_left_comm a b b, ← z_mul_assoc]
  have hN : (u.1 * u.1 + u.2 * u.2) * (v.1 * v.1 + v.2 * v.2) =
      ((u.1 * v.1) * (u.1 * v.1) + (u.2 * v.2) * (u.2 * v.2)) +
      ((u.1 * v.2) * (u.1 * v.2) + (u.2 * v.1) * (u.2 * v.1)) := by
    rw [z_add_mul, z_mul_add, z_mul_add, hsq u.1 v.1, hsq u.1 v.2, hsq u.2 v.1, hsq u.2 v.2,
        z_add4_swap, z_add_comm ((u.1 * v.2) * (u.1 * v.2)) ((u.2 * v.2) * (u.2 * v.2)),
        z_add4_swap, z_add_comm ((u.2 * v.1) * (u.2 * v.1)) ((u.1 * v.2) * (u.1 * v.2))]
  have h2m : (u.1 * v.1) * (u.2 * v.2) = (u.1 * v.2) * (u.2 * v.1) := by
    rw [z_mul_assoc u.1 v.1, z_mul_left_comm v.1 u.2 v.2, z_mul_comm v.1 v.2,
        z_mul_left_comm u.2 v.2 v.1, ← z_mul_assoc u.1 v.2]
  have hD : (u.1 * v.1 + u.2 * v.2) * (u.1 * v.1 + u.2 * v.2) =
      ((u.1 * v.1) * (u.1 * v.1) + (u.2 * v.2) * (u.2 * v.2)) +
      2 * ((u.1 * v.2) * (u.2 * v.1)) := by
    rw [← h2m]
    exact z_sq_add (u.1 * v.1) (u.2 * v.2)
  have hC : (u.1 * v.2 - u.2 * v.1) * (u.1 * v.2 - u.2 * v.1) =
      ((u.1 * v.2) * (u.1 * v.2) + (u.2 * v.1) * (u.2 * v.1)) -
      2 * ((u.1 * v.2) * (u.2 * v.1)) :=
    z_sq_sub (u.1 * v.2) (u.2 * v.1)
  rw [hN, hD, hC, z_add_comm ((u.1 * v.1) * (u.1 * v.1) + (u.2 * v.2) * (u.2 * v.2))
        ((u.1 * v.2) * (u.1 * v.2) + (u.2 * v.1) * (u.2 * v.1)),
      z_cancel_sub_cross]

theorem cauchy_schwarz_2d (u v : Vec2) :
    dot2 u v * dot2 u v ≤ normSq2 u * normSq2 v := by
  apply z_le_of_sub_nonneg
  rw [lagrange_identity_2d]
  exact z_sq_nonneg (cross2 u v)

theorem cauchy_schwarz_2d_eq_iff_cross_zero (u v : Vec2) :
    dot2 u v * dot2 u v = normSq2 u * normSq2 v ↔ cross2 u v = 0 :=
  Iff.intro
    (fun h => by
      have hsq : cross2 u v * cross2 u v = 0 := by
        rw [← lagrange_identity_2d, h, z_sub_self]
      exact (z_sq_eq_zero_iff (cross2 u v)).mp hsq)
    (fun hc => by
      have h0 : normSq2 u * normSq2 v - dot2 u v * dot2 u v = 0 := by
        rw [lagrange_identity_2d, hc, z_zero_mul]
      have h1 := congrArg (· + dot2 u v * dot2 u v) h0
      rw [z_sub_add_cancel, z_zero_add] at h1
      exact h1.symm)

theorem attn_bias_perturbation_cs_bound (c1 s1 c2 s2 : Int) (q db : Vec2) :
    dot2 (rot c1 s1 q) (rot c2 s2 db) * dot2 (rot c1 s1 q) (rot c2 s2 db) ≤
      (c1 * c1 + s1 * s1) * (c2 * c2 + s2 * s2) * normSq2 q * normSq2 db := by
  have h := cauchy_schwarz_2d (rot c1 s1 q) (rot c2 s2 db)
  rw [normSq2_rot, normSq2_rot] at h
  have hr (a b x y : Int) : (a * x) * (b * y) = a * b * x * y := by
    rw [z_mul_assoc a x (b * y), z_mul_left_comm x b y, ← z_mul_assoc a b, ← z_mul_assoc (a * b) x y]
  rw [hr] at h
  exact h

theorem attn_bias_perturbation_pythagorean_bound (c1 s1 d1 c2 s2 d2 : Int) (q db : Vec2)
    (h1 : c1 * c1 + s1 * s1 = d1 * d1) (h2 : c2 * c2 + s2 * s2 = d2 * d2) :
    dot2 (rot c1 s1 q) (rot c2 s2 db) * dot2 (rot c1 s1 q) (rot c2 s2 db) ≤
      (d1 * d1) * (d2 * d2) * normSq2 q * normSq2 db := by
  have h := attn_bias_perturbation_cs_bound c1 s1 c2 s2 q db
  rw [h1, h2] at h
  exact h

-- Extremizer: db = t * R_{t_q - t_k} q = t * R_k^T R_q q achieves EXACT Cauchy-Schwarz equality!
theorem attn_bias_perturbation_cs_equality (c1 s1 c2 s2 t : Int) (q : Vec2) :
    let rel := rotRelCoeff c2 s2 c1 s1
    let db := smul t (rot rel.1 rel.2 q)
    dot2 (rot c1 s1 q) (rot c2 s2 db) * dot2 (rot c1 s1 q) (rot c2 s2 db) =
      normSq2 (rot c1 s1 q) * normSq2 (rot c2 s2 db) := by
  dsimp
  have hrot : rot c2 s2 (smul t (rot (rotRelCoeff c2 s2 c1 s1).1 (rotRelCoeff c2 s2 c1 s1).2 q)) =
      smul (t * (c2 * c2 + s2 * s2)) (rot c1 s1 q) := by
    rw [rot_smul, ← rotT_rot_rel c2 s2 c1 s1 q, rot_rotT_scale]
    dsimp [smul]
    exact prod_eq (z_mul_assoc t _ _).symm (z_mul_assoc t _ _).symm
  rw [hrot]
  apply (cauchy_schwarz_2d_eq_iff_cross_zero _ _).mpr
  dsimp [cross2, smul]
  rw [z_mul_left_comm (rot c1 s1 q).1, z_mul_left_comm (rot c1 s1 q).2,
      z_mul_comm (rot c1 s1 q).2 (rot c1 s1 q).1, z_sub_self]

theorem attn_bias_perturbation_cs_value_at_extremizer (c1 s1 c2 s2 t : Int) (q : Vec2) :
    let rel := rotRelCoeff c2 s2 c1 s1
    let db := smul t (rot rel.1 rel.2 q)
    dot2 (rot c1 s1 q) (rot c2 s2 db) =
      t * (c1 * c1 + s1 * s1) * (c2 * c2 + s2 * s2) * normSq2 q := by
  dsimp
  rw [attn_logit_rel_pos_left, dot2_comm, dot2_smul_left]
  change t * normSq2 (rot (rotRelCoeff c2 s2 c1 s1).1 (rotRelCoeff c2 s2 c1 s1).2 q) = _
  rw [normSq2_rot]
  change t * (normSq2 (rotRelCoeff c2 s2 c1 s1) * normSq2 q) = _
  rw [rotRelCoeff_scale_mul]
  rw [z_mul_comm (c2 * c2 + s2 * s2) (c1 * c1 + s1 * s1), ← z_mul_assoc t, ← z_mul_assoc t]

private theorem cross_cs_step (a b c d : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d)
    (p q : Int) (hp : p * p ≤ a * b) (hq : q * q ≤ c * d) :
    (p + q) * (p + q) ≤ (a + c) * (b + d) := by
  have h2pq : 2 * (p * q) ≤ a * d + b * c := by
    have hnonneg_rhs : 0 ≤ a * d + b * c :=
      z_nonneg_add (z_nonneg_mul ha hd) (z_nonneg_mul hb hc)
    match z_lt_or_ge (p * q) 0 with
    | Or.inl hneg =>
      have h2neg : 2 * (p * q) ≤ 0 := by
        have t := z_mul_le_mul_of_nonneg_left (z_le_of_lt hneg) (z_nonneg_of_ofNat 2)
        rw [z_mul_zero] at t
        exact t
      exact z_le_trans h2neg hnonneg_rhs
    | Or.inr _ =>
      have hsq : (2 * (p * q)) * (2 * (p * q)) ≤ (a * d + b * c) * (a * d + b * c) := by
        have hmul1 : (p * p) * (q * q) ≤ (a * b) * (c * d) := by
          have t1 := z_mul_le_mul_of_nonneg_right hp (z_sq_nonneg q)
          have t2 := z_mul_le_mul_of_nonneg_left hq (z_nonneg_mul ha hb)
          exact z_le_trans t1 t2
        have h4 : 4 * ((p * p) * (q * q)) ≤ 4 * ((a * b) * (c * d)) :=
          z_mul_le_mul_of_nonneg_left hmul1 (z_nonneg_of_ofNat 4)
        have h_lhs : (2 * (p * q)) * (2 * (p * q)) = 4 * ((p * p) * (q * q)) :=
          z_two_mul_sq p q
        have h_abcd : (a * b) * (c * d) = (a * d) * (b * c) := by
          rw [z_mul_assoc a b, z_mul_left_comm b c d, z_mul_comm b d,
              z_mul_left_comm c d b, z_mul_comm c b, ← z_mul_assoc a d]
        have h_gap : (a * d + b * c) * (a * d + b * c) - 4 * ((a * d) * (b * c)) =
            (a * d - b * c) * (a * d - b * c) :=
          z_sq_add_sub_4 (a * d) (b * c)
        have h_amgm : 4 * ((a * b) * (c * d)) ≤ (a * d + b * c) * (a * d + b * c) := by
          rw [h_abcd]
          apply z_le_of_sub_nonneg
          rw [h_gap]
          exact z_sq_nonneg (a * d - b * c)
        rw [h_lhs]
        exact z_le_trans h4 h_amgm
      match z_lt_or_ge (a * d + b * c) (2 * (p * q)) with
      | Or.inl hlt =>
        have h1 : (a * d + b * c) * (a * d + b * c) ≤ (2 * (p * q)) * (a * d + b * c) :=
          z_mul_le_mul_of_nonneg_right (z_le_of_lt hlt) hnonneg_rhs
        have h2p : 0 < 2 * (p * q) := z_lt_of_le_of_lt hnonneg_rhs hlt
        have h2 : (2 * (p * q)) * (a * d + b * c) < (2 * (p * q)) * (2 * (p * q)) :=
          z_mul_lt_mul_of_pos_left hlt h2p
        exact False.elim (z_not_lt_self (z_lt_of_lt_of_le (z_lt_of_le_of_lt h1 h2) hsq))
      | Or.inr hle => exact hle
  have hexp1 : (p + q) * (p + q) = p * p + q * q + 2 * (p * q) := z_sq_add p q
  have hexp2 : (a + c) * (b + d) = a * b + c * d + (a * d + b * c) := by
    rw [z_add_mul, z_mul_add, z_mul_add, z_add4_outer, z_mul_comm c b]
  rw [hexp1, hexp2]
  have s1 : p * p + q * q ≤ a * b + c * d :=
    z_le_trans (z_add_le_add_right hp (q * q)) (z_add_le_add_left hq (a * b))
  exact z_le_trans (z_add_le_add_right s1 (2 * (p * q))) (z_add_le_add_left h2pq (a * b + c * d))

theorem block_cauchy_schwarz : ∀ (us vs : List Vec2),
    us.length = vs.length →
      blockDot us vs * blockDot us vs ≤ blockNormSq us * blockNormSq vs
  | List.nil, List.nil, _ => z_le_refl 0
  | u :: us, v :: vs, h => by
    dsimp [blockDot, blockNormSq]
    exact cross_cs_step (normSq2 u) (normSq2 v) (blockNormSq us) (blockNormSq vs)
      (normSq2_nonneg u) (normSq2_nonneg v) (blockNormSq_nonneg us) (blockNormSq_nonneg vs)
      (dot2 u v) (blockDot us vs)
      (cauchy_schwarz_2d u v)
      (block_cauchy_schwarz us vs (Nat.succ.inj h))
  | List.nil, _ :: _, h => nomatch h
  | _ :: _, List.nil, h => nomatch h

theorem block_attn_bias_perturbation_cs_bound (d1Sq d2Sq : Int)
    (thQ thK : List (Int × Int)) (qs dbs : List Vec2)
    (hQ : thQ.length = qs.length) (hK : thK.length = dbs.length)
    (hLen : qs.length = dbs.length)
    (hS1 : AllScaleSq d1Sq thQ) (hS2 : AllScaleSq d2Sq thK) :
    blockDot (blockRot thQ qs) (blockRot thK dbs) *
      blockDot (blockRot thQ qs) (blockRot thK dbs) ≤
      d1Sq * d2Sq * blockNormSq qs * blockNormSq dbs := by
  have hL : (blockRot thQ qs).length = (blockRot thK dbs).length :=
    Eq.trans (blockRot_length thQ qs hQ) (Eq.trans hLen (blockRot_length thK dbs hK).symm)
  have h := block_cauchy_schwarz (blockRot thQ qs) (blockRot thK dbs) hL
  rw [blockNormSq_rot_uniform d1Sq thQ qs hQ hS1, blockNormSq_rot_uniform d2Sq thK dbs hK hS2] at h
  have hr (a b x y : Int) : (a * x) * (b * y) = a * b * x * y := by
    rw [z_mul_assoc a x (b * y), z_mul_left_comm x b y, ← z_mul_assoc a b, ← z_mul_assoc (a * b) x y]
  rw [hr] at h
  exact h

-- ===========================================================================
-- Section 8: Bias Byte-Overhead (`bpw`) & Exact-Int vs Rounded-Grid Cancellation (7 public theorems)
-- ===========================================================================

theorem bias_overhead_independent_of_dout (dIn dOut wBits bBits : Nat) :
    (dOut * bBits) * (dIn * wBits) = (dOut * (dIn * wBits)) * bBits := by
  rw [n_mul_assoc, n_mul_comm bBits (dIn * wBits), ← n_mul_assoc]

theorem bias_overhead_sub_threshold (dIn dOut wBits bBits num den : Nat)
    (hCond : bBits * den < num * (dIn * wBits)) (hOut : 0 < dOut) :
    (dOut * bBits) * den < num * (dOut * (dIn * wBits)) := by
  have h := n_mul_lt_mul_of_pos_left hCond hOut
  rw [← n_mul_assoc dOut bBits den] at h
  rw [n_mul_left_comm dOut num (dIn * wBits)] at h
  exact h

theorem bias_overhead_bpw_bound (dIn dOut bBits maxNum den : Nat)
    (hCond : bBits * den < maxNum * dIn) (hOut : 0 < dOut) :
    (dOut * bBits) * den < maxNum * (dOut * dIn) := by
  have h := n_mul_lt_mul_of_pos_left hCond hOut
  rw [← n_mul_assoc dOut bBits den] at h
  rw [n_mul_left_comm dOut maxNum dIn] at h
  exact h

theorem exact_int_add_sub_cancel (b w : Int) : (b + w) - b = w := by
  rw [z_add_comm, z_add_sub_cancel]

theorem exact_int_pow2_bias_preserves_weight (p : Nat) (w : Int) :
    (intPow2 p + w) - intPow2 p = w :=
  exact_int_add_sub_cancel (intPow2 p) w

private theorem halfNat_double_add1 : ∀ q : Nat, halfNat (2 * q + 1) = q
  | 0 => rfl
  | q + 1 => by
    have h : 2 * (q + 1) + 1 = (2 * q + 1) + 2 := by
      rw [n_left_distrib 2 q 1, n_mul_one, n_add_assoc (2 * q) 2 1, n_add_comm 2 1, ← n_add_assoc]
    rw [h]
    exact congrArg Nat.succ (halfNat_double_add1 q)

private theorem oddNat_double_add1 : ∀ q : Nat, oddNat (2 * q + 1) = true
  | 0 => rfl
  | q + 1 => by
    have h : 2 * (q + 1) + 1 = (2 * q + 1) + 2 := by
      rw [n_left_distrib 2 q 1, n_mul_one, n_add_assoc (2 * q) 2 1, n_add_comm 2 1, ← n_add_assoc]
    rw [h]
    exact oddNat_double_add1 q

private theorem oddNat_double : ∀ m : Nat, oddNat (2 * m) = false
  | 0 => rfl
  | m + 1 => by
    have h : 2 * (m + 1) = 2 * m + 2 := by rw [n_left_distrib 2 m 1, n_mul_one]
    rw [h]
    exact oddNat_double m

-- Universal IEEE-754 tiesToEven absorption at 2^(k+2) (including binary64 at p = 53 = 51 + 2):
-- On the 2Z grid (ULP = 2), 2^(k+2) is divisible by 4, so 2^(k+2) + 1 rounds to 2^(k+2),
-- collapsing the residual to 0 while exact Int preserves 1.
theorem ties_to_even_absorbs_unit_at_pow2 (k : Nat) :
    roundNatToEvenGrid (natPow2 (k + 2) + 1) = natPow2 (k + 2) := by
  dsimp [roundNatToEvenGrid]
  have hpow : natPow2 (k + 2) = 2 * (2 * natPow2 k) := rfl
  rw [hpow, halfNat_double_add1 (2 * natPow2 k), oddNat_double_add1 (2 * natPow2 k),
      oddNat_double (natPow2 k)]
  rfl

-- Complementary tiesToEven witness: at odd-quotient midpoint 2*(2m+1)+1, rounding rounds UP to 2*(2m+2).
theorem ties_to_even_rounds_up_at_odd_double (m : Nat) :
    roundNatToEvenGrid (2 * (2 * m + 1) + 1) = 2 * (2 * m + 2) := by
  dsimp [roundNatToEvenGrid]
  rw [halfNat_double_add1 (2 * m + 1), oddNat_double_add1 (2 * m + 1), oddNat_double_add1 m]
  rfl

theorem pow2_cancellation_gap_exact_vs_rounded (k : Nat) :
    Int.ofNat (roundNatToEvenGrid (natPow2 (k + 2) + 1)) - intPow2 (k + 2) = 0 ∧
    (intPow2 (k + 2) + 1) - intPow2 (k + 2) = 1 :=
  And.intro
    (by
      rw [ties_to_even_absorbs_unit_at_pow2 k]
      exact z_sub_self (intPow2 (k + 2)))
    (exact_int_pow2_bias_preserves_weight (k + 2) 1)

end AffineBiasCert
