/-
SPDX-License-Identifier: Apache-2.0
Pure-Init Lean 4.36.0 Formal Certificate: Feistel-Had.16.3-BF16 Trellis Algebra (0 Mathlib, 0 Classical.choice,
0 sorryAx, 0 native_decide, 0 Lean.ofReduceBool, 0 Lean.trustCompiler).

Formally verifies the exact operator algebra composing:
  1. `trymirai/uzu` (MIT) `MiraiS` LUT-free Feistel hash bijection on `BitVec 32`
     (`0xCFCCB83F`, `0x584B4AA3`, `0x85EBCA6B`), explicit two-sided inverse,
     1-round Feistel fold involution, `state_pair_weights` 16-bit lane factorization,
     and adversarial corrupted-even-multiplier non-injectivity negative control.
  2. Exact 4-lane SWAR `biased_weights` equivalence across all `2^32` inputs
     (zero cross-nibble borrow, zero cross-byte carry), exact uniform moments
     (mean `111/2`, variance `1477/4`), and tight exact range `[0, 109]`
     (proving upstream comment values `110, 111` are algebraically unreachable).
  3. Exact IEEE-754 BF16 `| 0x4300` & dual-lane `| 0x43004300u` zero-rounding
     characterization (`exact iff x <= 128`, first break at `x = 129 -> 130`
     with exact binade-doubling formula `2 * x - 128`), contrast with FP16
     `| 0x6400` odd-exponent wraparound (`exact iff x <= 1023`, first break at
     `x = 1024 -> 0`), and `trellis_store_permuted` involution.
  4. Sloane Hall Class-III `Had.16.3` orthogonality (`H * H^T = 16 I`,
     `H^T * H = 16 I`), separation from Sylvester `H_16`, Parseval inner-product
     & norm preservation, Euclidean Trellis distortion isometry, exact 4-phase
     `column_sums` BF16 `| 0x4300` bias-correction dot-product identity, and
     adversarial single-sign perturbation negative control.
-/

namespace UzuFeistelBraid

/-! ## Section 1: Exact `MiraiS` Feistel Hash Bijectivity on `BitVec 32` -/

def HASH_MULTIPLIER : BitVec 32 := 0xCFCCB83F#32
def HASH_MULTIPLIER_INV : BitVec 32 := 0x321337BF#32
def HASH_INCREMENT : BitVec 32 := 0x584B4AA3#32
def HASH_AVALANCHE_MULTIPLIER : BitVec 32 := 0x85EBCA6B#32
def HASH_AVALANCHE_INV : BitVec 32 := 0xA5CB9243#32

def feistelFold (x : BitVec 32) : BitVec 32 :=
  x ^^^ (x >>> 16)

def hashWithoutFinalFold (s : BitVec 32) : BitVec 32 :=
  (feistelFold (s * HASH_MULTIPLIER + HASH_INCREMENT)) * HASH_AVALANCHE_MULTIPLIER

def hashWithoutFinalFoldInv (y : BitVec 32) : BitVec 32 :=
  (feistelFold (y * HASH_AVALANCHE_INV) - HASH_INCREMENT) * HASH_MULTIPLIER_INV

def fullFeistelHash (s : BitVec 32) : BitVec 32 :=
  feistelFold (hashWithoutFinalFold s)

def fullFeistelHashInv (y : BitVec 32) : BitVec 32 :=
  hashWithoutFinalFoldInv (feistelFold y)

theorem hash_mul_inv_right : HASH_MULTIPLIER * HASH_MULTIPLIER_INV = 1#32 := by decide
theorem hash_mul_inv_left : HASH_MULTIPLIER_INV * HASH_MULTIPLIER = 1#32 := by decide
theorem avalanche_mul_inv_right : HASH_AVALANCHE_MULTIPLIER * HASH_AVALANCHE_INV = 1#32 := by decide
theorem avalanche_mul_inv_left : HASH_AVALANCHE_INV * HASH_AVALANCHE_MULTIPLIER = 1#32 := by decide

/-- 1-round unbalanced Feistel fold `x ↦ x ^^^ (x >>> 16)` is an exact involution on `BitVec 32`. -/
theorem feistelFold_involutive (x : BitVec 32) : feistelFold (feistelFold x) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [feistelFold, BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  have h1 : x.getLsbD (16 + (16 + i)) = false := BitVec.getLsbD_of_ge x (16 + (16 + i)) (by omega)
  by_cases h16 : 16 + i < 32
  · simp only [h1]
    cases x.getLsbD i <;> cases x.getLsbD (16 + i) <;> rfl
  · have h2 : x.getLsbD (16 + i) = false := BitVec.getLsbD_of_ge x (16 + i) (by omega)
    simp [h1, h2]

theorem hashWithoutFinalFold_left_inv (s : BitVec 32) :
    hashWithoutFinalFoldInv (hashWithoutFinalFold s) = s := by
  unfold hashWithoutFinalFoldInv hashWithoutFinalFold
  rw [BitVec.mul_assoc, avalanche_mul_inv_right, BitVec.mul_one]
  rw [feistelFold_involutive]
  rw [BitVec.add_sub_cancel, BitVec.mul_assoc, hash_mul_inv_right, BitVec.mul_one]

theorem hashWithoutFinalFold_right_inv (y : BitVec 32) :
    hashWithoutFinalFold (hashWithoutFinalFoldInv y) = y := by
  unfold hashWithoutFinalFold hashWithoutFinalFoldInv
  rw [BitVec.mul_assoc, hash_mul_inv_left, BitVec.mul_one]
  rw [BitVec.sub_add_cancel, feistelFold_involutive]
  rw [BitVec.mul_assoc, avalanche_mul_inv_left, BitVec.mul_one]

/-- Exact left inverse of `fullFeistelHash` over all `2^32` 32-bit inputs. -/
theorem fullFeistelHash_left_inv (s : BitVec 32) :
    fullFeistelHashInv (fullFeistelHash s) = s := by
  unfold fullFeistelHashInv fullFeistelHash
  rw [feistelFold_involutive, hashWithoutFinalFold_left_inv]

/-- Exact right inverse of `fullFeistelHash` over all `2^32` 32-bit inputs. -/
theorem fullFeistelHash_right_inv (y : BitVec 32) :
    fullFeistelHash (fullFeistelHashInv y) = y := by
  unfold fullFeistelHash fullFeistelHashInv
  rw [hashWithoutFinalFold_right_inv, feistelFold_involutive]

theorem fullFeistelHash_injective (x y : BitVec 32) (h : fullFeistelHash x = fullFeistelHash y) :
    x = y := by
  have h1 := congrArg fullFeistelHashInv h
  rw [fullFeistelHash_left_inv, fullFeistelHash_left_inv] at h1
  exact h1

theorem fullFeistelHash_surjective (y : BitVec 32) : ∃ x : BitVec 32, fullFeistelHash x = y :=
  ⟨fullFeistelHashInv y, fullFeistelHash_right_inv y⟩

/-- Metal `insert_bits` specializations used in `trellis.h:100-101`. -/
def insertBits16Lo (base ins : BitVec 32) : BitVec 32 :=
  (base &&& 0xFFFF0000#32) ||| (ins &&& 0x0000FFFF#32)

def insertBits16Hi (base ins : BitVec 32) : BitVec 32 :=
  (base &&& 0x0000FFFF#32) ||| ((ins &&& 0x0000FFFF#32) <<< 16)

def statePairFolded (s0 s1 : BitVec 32) : BitVec 32 :=
  let h0 := hashWithoutFinalFold s0
  let h1 := hashWithoutFinalFold s1
  let lowHalves := insertBits16Hi h0 h1
  let highHalves := insertBits16Lo h1 (h0 >>> 16)
  lowHalves ^^^ highHalves

private theorem mask_lo16_bit (i : Nat) (hi : i < 32) :
    (0x0000FFFF#32).getLsbD i = decide (i < 16) := by
  have h : ∀ k : Fin 32, (0x0000FFFF#32).getLsbD k.val = decide (k.val < 16) := by decide
  exact h ⟨i, hi⟩

private theorem mask_hi16_bit (i : Nat) (hi : i < 32) :
    (0xFFFF0000#32).getLsbD i = decide (16 ≤ i) := by
  have h : ∀ k : Fin 32, (0xFFFF0000#32).getLsbD k.val = decide (16 ≤ k.val) := by decide
  exact h ⟨i, hi⟩

/-- Exact low-16-bit lane factorization of `state_pair_weights` (`trellis.h:97-103`). -/
theorem statePairFolded_lo (s0 s1 : BitVec 32) :
    statePairFolded s0 s1 &&& 0x0000FFFF#32 = fullFeistelHash s0 &&& 0x0000FFFF#32 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [statePairFolded, insertBits16Hi, insertBits16Lo, fullFeistelHash, feistelFold,
    BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor,
    BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight]
  rw [mask_lo16_bit i hi, mask_hi16_bit i hi]
  by_cases h16 : i < 16
  · have hnot : ¬ (16 ≤ i) := by omega
    simp [h16, hnot]
  · simp [h16]

/-- Exact high-16-bit lane factorization of `state_pair_weights` (`trellis.h:97-103`). -/
theorem statePairFolded_hi (s0 s1 : BitVec 32) :
    statePairFolded s0 s1 >>> 16 = fullFeistelHash s1 &&& 0x0000FFFF#32 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [statePairFolded, insertBits16Hi, insertBits16Lo, fullFeistelHash, feistelFold,
    BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor,
    BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight]
  rw [mask_lo16_bit i hi]
  by_cases h16 : i < 16
  · have hsum : 16 + i < 32 := by omega
    have hnot : ¬ (16 + i < 16) := by omega
    have hge : 16 ≤ 16 + i := by omega
    have hsub : 16 + i - 16 = i := by omega
    rw [mask_lo16_bit (16 + i) hsum, mask_hi16_bit (16 + i) hsum]
    simp only [h16, hsum, hnot, hge, hsub, decide_true, decide_false,
      Bool.and_true, Bool.and_false, Bool.or_false, Bool.false_or, Bool.true_and]
    rw [mask_lo16_bit i hi]
    simp [h16]
  · have hlo : (0x0000FFFF#32).getLsbD (16 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hhi : (0xFFFF0000#32).getLsbD (16 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have h0b : (hashWithoutFinalFold s0).getLsbD (16 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have h1b : (hashWithoutFinalFold s1).getLsbD (16 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have h0s : (hashWithoutFinalFold s0).getLsbD (16 + (16 + i)) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hge32 : ¬ (16 + i < 32) := by omega
    simp [h16, hge32, hlo, hhi, h0b, h1b, h0s]

/-- Negative Control: replacing odd `0xCFCCB83F` by even `0xCFCCB83E` breaks injectivity. -/
def corruptedEvenHash (s : BitVec 32) : BitVec 32 :=
  feistelFold ((feistelFold (s * 0xCFCCB83E#32 + HASH_INCREMENT)) * HASH_AVALANCHE_MULTIPLIER)

theorem evenMultiplier_collision :
    (0#32 ≠ 0x80000000#32) ∧ corruptedEvenHash 0#32 = corruptedEvenHash 0x80000000#32 := by
  decide

/-! ## Section 2: Exact 4-Lane SWAR `biased_weights` Equivalence & Tight `[0, 109]` Bound -/

def TWO_BIT_FIELDS_MASK : BitVec 32 := 0x33333333#32
def BYTE_NIBBLES_MASK : BitVec 32 := 0x0F0F0F0F#32

/-- Scalar specification of `trellis.h:88`:
    `weight + 54 = 8 * (sum of four 2-bit fields) + ((3 * (b & 15)) & 15)`. -/
def biasedWeightNat (b : Nat) : Nat :=
  let b0 := b % 4
  let b1 := (b / 4) % 4
  let b2 := (b / 16) % 4
  let b3 := (b / 64) % 4
  8 * (b0 + b1 + b2 + b3) + ((3 * (b % 16)) % 16)

def biasedWeightByte (b : BitVec 8) : Nat :=
  biasedWeightNat b.toNat

/-- Exact 32-bit SWAR implementation from `trymirai/uzu` `trellis.h:89-95`. -/
def biasedWeightsSWAR (u : BitVec 32) : BitVec 32 :=
  let nibbleFieldSums := u - 3#32 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK)
  let byteFieldSums := (nibbleFieldSums + (nibbleFieldSums >>> 4)) &&& BYTE_NIBBLES_MASK
  let lowNibbleDither := ((u &&& BYTE_NIBBLES_MASK) * 3#32) &&& BYTE_NIBBLES_MASK
  (byteFieldSums <<< 3) + lowNibbleDither

def extractByte (u : BitVec 32) (lane : Fin 4) : BitVec 8 :=
  (u >>> (8 * lane.val)).setWidth 8

/-- Depth-16 factorization proving any predicate on `b < 256` from a `Fin 16 × Fin 16` check. -/
private theorem forall_byte_of_16 (P : Nat → Prop)
    (h : ∀ hi lo : Fin 16, P (16 * hi.val + lo.val)) (b : Nat) (hb : b < 256) : P b := by
  have h1 := h ⟨b / 16, by omega⟩ ⟨b % 16, Nat.mod_lt _ (by decide)⟩
  have heq : 16 * (b / 16) + b % 16 = b := by omega
  rw [heq] at h1
  exact h1

/-- Tight upper bound `<= 109` across all 256 byte values (via depth-16 `Fin 16 × Fin 16` check). -/
theorem biasedWeightNat_le_109 (b : Nat) (hb : b < 256) : biasedWeightNat b ≤ 109 := by
  apply forall_byte_of_16 (fun n => biasedWeightNat n ≤ 109) _ b hb
  decide

theorem biasedWeightByte_le_109 (b : BitVec 8) : biasedWeightByte b ≤ 109 :=
  biasedWeightNat_le_109 b.toNat b.isLt

theorem biasedWeightByte_min_witness : biasedWeightByte 0x00#8 = 0 := by decide
theorem biasedWeightByte_max_witness : biasedWeightByte 0xFF#8 = 109 := by decide

/-- Proves that `110` and `111` (quoted in `moe_trellis.h:9`'s `0..111` comment) are unreachable. -/
theorem biasedWeightByte_unreachable_110_111 (b : BitVec 8) :
    biasedWeightByte b ≠ 110 ∧ biasedWeightByte b ≠ 111 := by
  have h := biasedWeightByte_le_109 b
  exact ⟨by omega, by omega⟩

/-- Depth-16 block summation helper for exact 256-byte moment theorems without recursion overflow. -/
def sum16Nat (f : Nat → Nat) (base : Nat) : Nat :=
  f (base + 0) + f (base + 1) + f (base + 2) + f (base + 3) +
  f (base + 4) + f (base + 5) + f (base + 6) + f (base + 7) +
  f (base + 8) + f (base + 9) + f (base + 10) + f (base + 11) +
  f (base + 12) + f (base + 13) + f (base + 14) + f (base + 15)

def sum256Nat (f : Nat → Nat) : Nat :=
  sum16Nat (fun hi => sum16Nat f (16 * hi)) 0

/-- Exact mean `14208 / 256 = 111 / 2 = 55.5` over uniform bytes `0..255`. -/
theorem biasedWeight_uniform_sum_exact :
    sum256Nat biasedWeightNat = 14208 := by decide

/-- Exact variance `378112 / (4 * 256) = 1477 / 4 = 369.25` over uniform bytes `0..255`. -/
theorem biasedWeight_uniform_sq_centered_sum_exact :
    sum256Nat (fun b =>
      let d := 2 * biasedWeightNat b
      let diff := if d ≥ 111 then d - 111 else 111 - d
      diff * diff) = 378112 := by decide

/- Base-256 constructive lane algebra proving 0 cross-nibble borrow and 0 cross-byte carry
   across all `2^32` 32-bit words without `bv_decide` or external SAT reflection. -/

private theorem testBit_add_256 (a b i : Nat) (ha : a < 256) :
    (a + 256 * b).testBit i = if i < 8 then a.testBit i else b.testBit (i - 8) := by
  have h1 : a + 256 * b = 2 ^ 8 * b + a := by omega
  rw [h1]
  exact Nat.testBit_two_pow_mul_add b ha i

private def laneShift2Mask (b : Nat) : Nat := (b / 4) &&& 0x33
private def laneNibbleSum (b : Nat) : Nat := b - 3 * laneShift2Mask b
private def laneByteFieldSum (b : Nat) : Nat := (laneNibbleSum b + laneNibbleSum b / 16) % 16
private def laneDither (b : Nat) : Nat := (3 * (b % 16)) % 16

private theorem lane_algebra_exact (b : Nat) (hb : b < 256) :
    3 * laneShift2Mask b ≤ b ∧
    laneNibbleSum b ≤ 102 ∧
    laneNibbleSum b % 16 ≤ 6 ∧
    laneByteFieldSum b < 16 ∧
    8 * laneByteFieldSum b + laneDither b = biasedWeightNat b := by
  apply forall_byte_of_16 (fun n =>
    3 * laneShift2Mask n ≤ n ∧
    laneNibbleSum n ≤ 102 ∧
    laneNibbleSum n % 16 ≤ 6 ∧
    laneByteFieldSum n < 16 ∧
    8 * laneByteFieldSum n + laneDither n = biasedWeightNat n) _ b hb
  decide

private theorem nat_and_byte_mask_decomp (m v0 v1 v2 v3 : Nat)
    (hm : m < 256) (h0 : v0 < 256) (h1 : v1 < 256) (h2 : v2 < 256) :
    (v0 + 256 * (v1 + 256 * (v2 + 256 * v3))) &&& (m + 256 * (m + 256 * (m + 256 * m))) =
    (v0 &&& m) + 256 * ((v1 &&& m) + 256 * ((v2 &&& m) + 256 * (v3 &&& m))) := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hm0 : (v0 &&& m) < 256 := Nat.lt_of_le_of_lt Nat.and_le_left h0
  have hm1 : (v1 &&& m) < 256 := Nat.lt_of_le_of_lt Nat.and_le_left h1
  have hm2 : (v2 &&& m) < 256 := Nat.lt_of_le_of_lt Nat.and_le_left h2
  simp only [Nat.testBit_and]
  rw [testBit_add_256 _ _ i h0, testBit_add_256 _ _ i hm, testBit_add_256 _ _ i hm0]
  by_cases hi8 : i < 8
  · simp [hi8]
  · simp only [hi8, ↓reduceIte]
    rw [testBit_add_256 _ _ (i - 8) h1, testBit_add_256 _ _ (i - 8) hm, testBit_add_256 _ _ (i - 8) hm1]
    by_cases hi16 : i - 8 < 8
    · simp [hi16]
    · simp only [hi16, ↓reduceIte]
      rw [testBit_add_256 _ _ (i - 8 - 8) h2, testBit_add_256 _ _ (i - 8 - 8) hm, testBit_add_256 _ _ (i - 8 - 8) hm2]
      by_cases hi24 : i - 8 - 8 < 8
      · simp [hi24]
      · simp [hi24]

private theorem nat_and_0x0F_eq_mod16 (x : Nat) : (x &&& 0x0F) = x % 16 := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and]
  have h16 : (16 : Nat) = 2 ^ 4 := by decide
  rw [h16, Nat.testBit_mod_two_pow]
  by_cases hi : i < 4
  · have h0f : (0x0F : Nat).testBit i = true := by
      match i with
      | 0 => decide
      | 1 => decide
      | 2 => decide
      | 3 => decide
      | _ + 4 => exact absurd hi (by omega)
    simp [hi, h0f]
  · have h0f : (0x0F : Nat).testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : (0x0F : Nat) < 2 ^ 4)
        (Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_of_not_lt hi)))
    simp [hi, h0f]

private theorem shift2_and_0x33_byte (b c : Nat) (hb : b < 256) :
    ((b / 4 + 64 * (c % 4)) &&& 0x33) = (b / 4) &&& 0x33 := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and]
  have h64 : b / 4 + 64 * (c % 4) = 2 ^ 6 * (c % 4) + b / 4 := by omega
  rw [h64, Nat.testBit_two_pow_mul_add (c % 4) (by omega) i]
  by_cases hi : i < 6
  · simp [hi]
  · have h33 : (0x33 : Nat).testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : (0x33 : Nat) < 2 ^ 6)
        (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hi)))
    simp [hi, h33]

private theorem base256_div4 (b0 b1 b2 b3 : Nat) (_h0 : b0 < 256) (_h1 : b1 < 256) (_h2 : b2 < 256) :
    (b0 + 256 * (b1 + 256 * (b2 + 256 * b3))) / 4 =
    (b0 / 4 + 64 * (b1 % 4)) + 256 * ((b1 / 4 + 64 * (b2 % 4)) +
      256 * ((b2 / 4 + 64 * (b3 % 4)) + 256 * (b3 / 4))) := by
  omega

private theorem base256_div16 (n0 n1 n2 n3 : Nat) (_h0 : n0 < 256) (_h1 : n1 < 256) (_h2 : n2 < 256) :
    (n0 + 256 * (n1 + 256 * (n2 + 256 * n3))) / 16 =
    (n0 / 16 + 16 * (n1 % 16)) + 256 * ((n1 / 16 + 16 * (n2 % 16)) +
      256 * ((n2 / 16 + 16 * (n3 % 16)) + 256 * (n3 / 16))) := by
  omega

private theorem base256_pack_bytes (u : BitVec 32) :
    u.toNat =
      (u.toNat % 256) +
      256 * (((u.toNat / 256) % 256) +
        256 * (((u.toNat / 65536) % 256) +
          256 * ((u.toNat / 16777216) % 256))) := by
  have hu : u.toNat < 4294967296 := u.isLt
  omega

private theorem swar_base256_core (u : BitVec 32) (b0 b1 b2 b3 : Nat)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256)
    (hu_eq : u.toNat = b0 + 256 * (b1 + 256 * (b2 + 256 * b3))) :
    (biasedWeightsSWAR u).toNat =
      biasedWeightNat b0 +
      256 * (biasedWeightNat b1 +
        256 * (biasedWeightNat b2 +
          256 * biasedWeightNat b3)) := by
  have ha0 := lane_algebra_exact b0 hb0
  have ha1 := lane_algebra_exact b1 hb1
  have ha2 := lane_algebra_exact b2 hb2
  have ha3 := lane_algebra_exact b3 hb3
  -- Step 1: ((u >>> 2) &&& 0x33333333).toNat
  have h_s2 : ((u >>> 2) &&& TWO_BIT_FIELDS_MASK).toNat =
      laneShift2Mask b0 + 256 * (laneShift2Mask b1 + 256 * (laneShift2Mask b2 + 256 * laneShift2Mask b3)) := by
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hu_eq]
    have h4 : (2 : Nat) ^ 2 = 4 := by decide
    have hmask : TWO_BIT_FIELDS_MASK.toNat = 0x33 + 256 * (0x33 + 256 * (0x33 + 256 * 0x33)) := by decide
    rw [h4, hmask, base256_div4 b0 b1 b2 b3 hb0 hb1 hb2]
    rw [nat_and_byte_mask_decomp 0x33 _ _ _ _ (by decide) (by omega) (by omega) (by omega)]
    rw [shift2_and_0x33_byte b0 b1 hb0, shift2_and_0x33_byte b1 b2 hb1, shift2_and_0x33_byte b2 b3 hb2]
    rfl
  -- Step 2: nibbleFieldSums.toNat (zero cross-byte borrow!)
  let nib := u - 3#32 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK)
  have h_nib : nib.toNat =
      laneNibbleSum b0 + 256 * (laneNibbleSum b1 + 256 * (laneNibbleSum b2 + 256 * laneNibbleSum b3)) := by
    have h3q_le : 3 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK).toNat ≤ u.toNat := by
      rw [h_s2, hu_eq]
      have h0 := ha0.1; have h1 := ha1.1; have h2 := ha2.1; have h3 := ha3.1
      omega
    have hmul_toNat : (3#32 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK)).toNat =
        3 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK).toNat := by
      rw [BitVec.toNat_mul]
      have h3m : (3#32).toNat = 3 := by decide
      have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
      have hu_lt : u.toNat < 4294967296 := u.isLt
      rw [h3m, hpow]
      exact Nat.mod_eq_of_lt (by omega)
    have hsub_toNat : nib.toNat = u.toNat - 3 * ((u >>> 2) &&& TWO_BIT_FIELDS_MASK).toNat := by
      dsimp only [nib]
      rw [BitVec.toNat_sub, hmul_toNat]
      have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
      have hu_lt : u.toNat < 4294967296 := u.isLt
      rw [hpow]
      omega
    rw [hsub_toNat, hu_eq, h_s2]
    dsimp only [laneNibbleSum]
    have h0 := ha0.1; have h1 := ha1.1; have h2 := ha2.1; have h3 := ha3.1
    omega
  -- Step 3: byteFieldSums.toNat (each byte sum <= 102 + 6 + 96 = 204 < 256, zero cross-byte carry!)
  let bfs := (nib + (nib >>> 4)) &&& BYTE_NIBBLES_MASK
  have h_bfs : bfs.toNat =
      laneByteFieldSum b0 + 256 * (laneByteFieldSum b1 + 256 * (laneByteFieldSum b2 + 256 * laneByteFieldSum b3)) := by
    have hn0 := ha0.2.1; have hn1 := ha1.2.1; have hn2 := ha2.2.1; have hn3 := ha3.2.1
    have hm1 := ha1.2.2.1; have hm2 := ha2.2.2.1; have hm3 := ha3.2.2.1
    have hnib_shift : (nib >>> 4).toNat =
        (laneNibbleSum b0 / 16 + 16 * (laneNibbleSum b1 % 16)) +
        256 * ((laneNibbleSum b1 / 16 + 16 * (laneNibbleSum b2 % 16)) +
          256 * ((laneNibbleSum b2 / 16 + 16 * (laneNibbleSum b3 % 16)) +
            256 * (laneNibbleSum b3 / 16))) := by
      rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, h_nib]
      have h16 : (2 : Nat) ^ 4 = 16 := by decide
      rw [h16]
      exact base256_div16 _ _ _ _ (by omega) (by omega) (by omega)
    have hadd_clean : (nib + (nib >>> 4)).toNat =
        (laneNibbleSum b0 + laneNibbleSum b0 / 16 + 16 * (laneNibbleSum b1 % 16)) +
        256 * ((laneNibbleSum b1 + laneNibbleSum b1 / 16 + 16 * (laneNibbleSum b2 % 16)) +
          256 * ((laneNibbleSum b2 + laneNibbleSum b2 / 16 + 16 * (laneNibbleSum b3 % 16)) +
            256 * (laneNibbleSum b3 + laneNibbleSum b3 / 16))) := by
      rw [BitVec.toNat_add, h_nib, hnib_shift]
      have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
      rw [hpow]
      omega
    dsimp only [bfs]
    rw [BitVec.toNat_and, hadd_clean]
    have hm_n : BYTE_NIBBLES_MASK.toNat = 0x0F + 256 * (0x0F + 256 * (0x0F + 256 * 0x0F)) := by decide
    rw [hm_n, nat_and_byte_mask_decomp 0x0F _ _ _ _ (by decide) (by omega) (by omega) (by omega)]
    simp only [nat_and_0x0F_eq_mod16]
    have hmod16_add : ∀ a m : Nat, (a + 16 * m) % 16 = a % 16 := fun a m => by omega
    rw [hmod16_add, hmod16_add, hmod16_add]
    rfl
  -- Step 4: lowNibbleDither.toNat
  let dither := ((u &&& BYTE_NIBBLES_MASK) * 3#32) &&& BYTE_NIBBLES_MASK
  have h_dither : dither.toNat =
      laneDither b0 + 256 * (laneDither b1 + 256 * (laneDither b2 + 256 * laneDither b3)) := by
    have hm_n : BYTE_NIBBLES_MASK.toNat = 0x0F + 256 * (0x0F + 256 * (0x0F + 256 * 0x0F)) := by decide
    have hu_and : (u &&& BYTE_NIBBLES_MASK).toNat =
        (b0 % 16) + 256 * ((b1 % 16) + 256 * ((b2 % 16) + 256 * (b3 % 16))) := by
      rw [BitVec.toNat_and, hu_eq, hm_n]
      rw [nat_and_byte_mask_decomp 0x0F b0 b1 b2 b3 (by decide) hb0 hb1 hb2]
      simp only [nat_and_0x0F_eq_mod16]
    have hmul3 : ((u &&& BYTE_NIBBLES_MASK) * 3#32).toNat =
        (3 * (b0 % 16)) + 256 * ((3 * (b1 % 16)) + 256 * ((3 * (b2 % 16)) + 256 * (3 * (b3 % 16)))) := by
      rw [BitVec.toNat_mul, hu_and]
      have h3t : (3#32).toNat = 3 := by decide
      have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
      rw [h3t, hpow]
      omega
    dsimp only [dither]
    rw [BitVec.toNat_and, hmul3, hm_n]
    rw [nat_and_byte_mask_decomp 0x0F _ _ _ _ (by decide) (by omega) (by omega) (by omega)]
    simp only [nat_and_0x0F_eq_mod16]
    rfl
  -- Step 5: Combine (bfs <<< 3) + dither (each lane <= 109 < 256, zero cross-byte carry!)
  change ((bfs <<< 3) + dither).toNat = _
  have h_shl : (bfs <<< 3).toNat =
      (8 * laneByteFieldSum b0) + 256 * ((8 * laneByteFieldSum b1) +
        256 * ((8 * laneByteFieldSum b2) + 256 * (8 * laneByteFieldSum b3))) := by
    rw [BitVec.toNat_shiftLeft, h_bfs, Nat.shiftLeft_eq]
    have hf0 := ha0.2.2.2.1; have hf1 := ha1.2.2.2.1; have hf2 := ha2.2.2.2.1; have hf3 := ha3.2.2.2.1
    have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
    have h8 : (2 : Nat) ^ 3 = 8 := by decide
    rw [hpow, h8]
    omega
  rw [BitVec.toNat_add, h_shl, h_dither]
  have heq0 := ha0.2.2.2.2; have hle0 := biasedWeightNat_le_109 b0 hb0
  have heq1 := ha1.2.2.2.2; have hle1 := biasedWeightNat_le_109 b1 hb1
  have heq2 := ha2.2.2.2.2; have hle2 := biasedWeightNat_le_109 b2 hb2
  have heq3 := ha3.2.2.2.2; have hle3 := biasedWeightNat_le_109 b3 hb3
  have hpow : (2 : Nat) ^ 32 = 4294967296 := by decide
  rw [hpow]
  omega

/-- Exact 4-lane value theorem: `biasedWeightsSWAR u` equals the base-256 packing of
    `biasedWeightNat` applied independently to all four byte lanes of `u`. -/
theorem biasedWeightsSWAR_toNat_exact (u : BitVec 32) :
    let b0 := u.toNat % 256
    let b1 := (u.toNat / 256) % 256
    let b2 := (u.toNat / 65536) % 256
    let b3 := (u.toNat / 16777216) % 256
    (biasedWeightsSWAR u).toNat =
      biasedWeightNat b0 +
      256 * (biasedWeightNat b1 +
        256 * (biasedWeightNat b2 +
          256 * biasedWeightNat b3)) :=
  swar_base256_core u (u.toNat % 256) ((u.toNat / 256) % 256) ((u.toNat / 65536) % 256)
    ((u.toNat / 16777216) % 256)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
    (base256_pack_bytes u)

private theorem base256_byte0 (w0 w1 w2 w3 : Nat)
    (h0 : w0 < 256) (_h1 : w1 < 256) (_h2 : w2 < 256) (_h3 : w3 < 256) :
    (w0 + 256 * (w1 + 256 * (w2 + 256 * w3))) % 256 = w0 := by
  omega

private theorem base256_byte1 (w0 w1 w2 w3 : Nat)
    (_h0 : w0 < 256) (h1 : w1 < 256) (_h2 : w2 < 256) (_h3 : w3 < 256) :
    ((w0 + 256 * (w1 + 256 * (w2 + 256 * w3))) / 256) % 256 = w1 := by
  omega

private theorem base256_byte2 (w0 w1 w2 w3 : Nat)
    (_h0 : w0 < 256) (_h1 : w1 < 256) (h2 : w2 < 256) (_h3 : w3 < 256) :
    ((w0 + 256 * (w1 + 256 * (w2 + 256 * w3))) / 65536) % 256 = w2 := by
  omega

private theorem base256_byte3 (w0 w1 w2 w3 : Nat)
    (_h0 : w0 < 256) (_h1 : w1 < 256) (_h2 : w2 < 256) (_h3 : w3 < 256) :
    ((w0 + 256 * (w1 + 256 * (w2 + 256 * w3))) / 16777216) % 256 = w3 := by
  omega

private theorem biasedWeightsSWAR_lane_toNat_eq (u : BitVec 32) (lane : Fin 4) :
    (extractByte (biasedWeightsSWAR u) lane).toNat = biasedWeightByte (extractByte u lane) := by
  have h := biasedWeightsSWAR_toNat_exact u
  dsimp only at h
  have hle0 := biasedWeightNat_le_109 (u.toNat % 256) (Nat.mod_lt _ (by omega))
  have hle1 := biasedWeightNat_le_109 ((u.toNat / 256) % 256) (Nat.mod_lt _ (by omega))
  have hle2 := biasedWeightNat_le_109 ((u.toNat / 65536) % 256) (Nat.mod_lt _ (by omega))
  have hle3 := biasedWeightNat_le_109 ((u.toNat / 16777216) % 256) (Nat.mod_lt _ (by omega))
  match lane with
  | ⟨0, _⟩ =>
    simp only [extractByte, biasedWeightByte, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, Nat.mul_zero, Nat.pow_zero, Nat.div_one, Nat.reducePow]
    rw [h]; omega
  | ⟨1, _⟩ =>
    simp only [extractByte, biasedWeightByte, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, Nat.mul_one, Nat.reducePow]
    rw [h]; omega
  | ⟨2, _⟩ =>
    simp only [extractByte, biasedWeightByte, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, Nat.reduceMul, Nat.reducePow]
    rw [h]; omega
  | ⟨3, _⟩ =>
    simp only [extractByte, biasedWeightByte, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, Nat.reduceMul, Nat.reducePow]
    rw [h]; omega
  | ⟨n + 4, hlt⟩ => exact absurd hlt (by omega)

/-- Exact per-lane SWAR equivalence across all `2^32` 32-bit inputs and all 4 byte lanes. -/
theorem biasedWeightsSWAR_lane_eq (u : BitVec 32) (lane : Fin 4) :
    extractByte (biasedWeightsSWAR u) lane = BitVec.ofNat 8 (biasedWeightByte (extractByte u lane)) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat]
  have hb := biasedWeightByte_le_109 (extractByte u lane)
  rw [Nat.mod_eq_of_lt (by omega)]
  exact biasedWeightsSWAR_lane_toNat_eq u lane

/-- Corollary: every output byte lane of `biasedWeightsSWAR u` is `<= 109` (strictly inside BF16 exact domain `<= 128`). -/
theorem biasedWeightsSWAR_lanes_le_109 (u : BitVec 32) (lane : Fin 4) :
    (extractByte (biasedWeightsSWAR u) lane).toNat ≤ 109 := by
  rw [biasedWeightsSWAR_lane_toNat_eq]
  exact biasedWeightByte_le_109 (extractByte u lane)

/-! ## Section 3: Exact IEEE-754 BF16 `| 0x43004300u` & FP16 `| 0x6400` Theorems -/

def bf16Sign (bits : BitVec 16) : Nat := (bits.toNat / 32768) % 2
def bf16Exp (bits : BitVec 16) : Nat := (bits.toNat / 128) % 256
def bf16Mant (bits : BitVec 16) : Nat := bits.toNat % 128

/-- Exact integer IEEE-754 BF16 value for non-negative normal BF16 with biased exponent `e >= 134`. -/
def bf16ExactNat (bits : BitVec 16) : Nat :=
  (128 + bf16Mant bits) * (2 ^ (bf16Exp bits - 134))

/-- General exact dyadic rational `(num, shift)` representing `num / 2^shift` for all finite IEEE-754 BF16 values. -/
structure Dyadic where
  num : Int
  shift : Nat
deriving DecidableEq

def bf16ToDyadic (bits : BitVec 16) : Dyadic :=
  let s : Int := if bf16Sign bits == 1 then -1 else 1
  let e := bf16Exp bits
  let m := bf16Mant bits
  if e == 0 then
    ⟨s * Int.ofNat m, 133⟩
  else if e ≥ 134 then
    ⟨s * Int.ofNat ((128 + m) * 2 ^ (e - 134)), 0⟩
  else
    ⟨s * Int.ofNat (128 + m), 134 - e⟩

private theorem bf16_or_4300_toNat (x : BitVec 8) :
    (x.setWidth 16 ||| 0x4300#16).toNat = 0x4300 + x.toNat := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.toNat_or, BitVec.toNat_setWidth, Nat.testBit_or]
  have hxlt : x.toNat < 256 := x.isLt
  have hmod : x.toNat % 2 ^ 16 = x.toNat := Nat.mod_eq_of_lt (by omega)
  have h43 : (0x4300#16).toNat = 0x4300 := by decide
  rw [hmod, h43]
  have hadd : (0x4300 : Nat) + x.toNat = 2 ^ 8 * 0x43 + x.toNat := by omega
  have h43s : (0x4300 : Nat) = 2 ^ 8 * 0x43 + 0 := by decide
  rw [hadd, Nat.testBit_two_pow_mul_add 0x43 hxlt i]
  by_cases hi : i < 8
  · rw [h43s, Nat.testBit_two_pow_mul_add 0x43 (by omega) i]
    simp [hi]
  · have hge : 8 ≤ i := Nat.le_of_not_lt hi
    have hx_hi : x.toNat.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hxlt (Nat.pow_le_pow_right (n := 2) (by decide) hge))
    rw [hx_hi, Bool.false_or, h43s, Nat.testBit_two_pow_mul_add 0x43 (by omega) i]
    simp [hi]

/-- Exact piecewise IEEE-754 BF16 value of `x | 0x4300` for every byte `x : BitVec 8`
    (pure algebraic proof, zero `Fin 256` recursion). -/
theorem bf16_or_4300_exact_piecewise (x : BitVec 8) :
    let packed := x.setWidth 16 ||| 0x4300#16
    bf16Sign packed = 0 ∧
    bf16ToDyadic packed = ⟨Int.ofNat (bf16ExactNat packed), 0⟩ ∧
    (x.toNat ≤ 128 → bf16ExactNat packed = 128 + x.toNat) ∧
    (129 ≤ x.toNat → bf16ExactNat packed = 2 * x.toNat) := by
  intro packed
  have hpn : packed.toNat = 0x4300 + x.toNat := bf16_or_4300_toNat x
  have hxlt : x.toNat < 256 := x.isLt
  have hsign : bf16Sign packed = 0 := by unfold bf16Sign; rw [hpn]; omega
  have hexp_ge : 134 ≤ bf16Exp packed := by unfold bf16Exp; rw [hpn]; omega
  have hexp_ne0 : (bf16Exp packed == 0) = false := by
    have hne : bf16Exp packed ≠ 0 := by omega
    have hbeq : ((bf16Exp packed).beq 0 = true) = (bf16Exp packed = 0) := Nat.beq_eq
    cases hb : (bf16Exp packed == 0) with
    | false => rfl
    | true =>
      exfalso
      apply hne
      exact hbeq ▸ hb
  have hdy : bf16ToDyadic packed = ⟨Int.ofNat (bf16ExactNat packed), 0⟩ := by
    unfold bf16ToDyadic bf16ExactNat
    dsimp only
    rw [hsign]
    have hs0 : ((0 : Nat) == 1) = false := rfl
    rw [hs0, hexp_ne0]
    simp only [Bool.false_eq_true, ↓reduceIte, hexp_ge, Int.one_mul]
  refine ⟨hsign, hdy, ?_, ?_⟩
  · intro hle
    by_cases h127 : x.toNat ≤ 127
    · have he : bf16Exp packed = 134 := by unfold bf16Exp; rw [hpn]; omega
      have hm : bf16Mant packed = x.toNat := by unfold bf16Mant; rw [hpn]; omega
      unfold bf16ExactNat; rw [he, hm]; simp
    · have h128 : x.toNat = 128 := by omega
      have he : bf16Exp packed = 135 := by unfold bf16Exp; rw [hpn]; omega
      have hm : bf16Mant packed = 0 := by unfold bf16Mant; rw [hpn]; omega
      unfold bf16ExactNat; rw [he, hm, h128]
  · intro hgt
    have he : bf16Exp packed = 135 := by unfold bf16Exp; rw [hpn]; omega
    have hm : bf16Mant packed = x.toNat - 128 := by unfold bf16Mant; rw [hpn]; omega
    have hp2 : 2 ^ (135 - 134) = 2 := by decide
    unfold bf16ExactNat; rw [he, hm, hp2]; omega

/-- Exact if-and-only-if domain characterization of `bf16(x | 0x4300) - 128 = x`.
    Exact on `[0, 128]` (`129` values, including binade boundary `x = 128`),
    strictly breaks for `[129, 255]` (`2*x - 128 > x`). -/
theorem bf16_or_4300_exact_iff (x : BitVec 8) :
    bf16ExactNat (x.setWidth 16 ||| 0x4300#16) - 128 = x.toNat ↔ x.toNat ≤ 128 := by
  have hp := bf16_or_4300_exact_piecewise x
  constructor
  · intro h
    by_cases hle : x.toNat ≤ 128
    · exact hle
    · have hgt : 129 ≤ x.toNat := by omega
      have h2 := hp.2.2.2 hgt
      omega
  · intro hle
    have h1 := hp.2.2.1 hle
    omega

/-- First failure witness for BF16 `| 0x4300`: at `x = 129`, decoded value is `258`, so `258 - 128 = 130 ≠ 129`. -/
theorem bf16_or_4300_first_break_129 :
    bf16ExactNat ((129#8).setWidth 16 ||| 0x4300#16) = 258 ∧
    bf16ExactNat ((129#8).setWidth 16 ||| 0x4300#16) - 128 = 130 := by
  decide

/-- Dual-lane 32-bit BF16 register unpack from `moe_trellis.h:125-146`. -/
def unpackEvenBF16 (u : BitVec 32) : BitVec 32 :=
  (u &&& 0x00FF00FF#32) ||| 0x43004300#32

def unpackOddBF16 (u : BitVec 32) : BitVec 32 :=
  ((u >>> 8) &&& 0x00FF00FF#32) ||| 0x43004300#32

def loHalf16 (w : BitVec 32) : BitVec 16 := w.setWidth 16
def hiHalf16 (w : BitVec 32) : BitVec 16 := (w >>> 16).setWidth 16

private theorem bit_or_43004300_lo (u : BitVec 32) :
    loHalf16 ((u &&& 0x00FF00FF#32) ||| 0x43004300#32) =
    (extractByte u ⟨0, by decide⟩).setWidth 16 ||| 0x4300#16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [loHalf16, extractByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_or,
    BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  have h1 : ∀ k : Fin 16, (0x00FF00FF#32).getLsbD k.val = decide (k.val < 8) := by decide
  have h2 : ∀ k : Fin 16, (0x43004300#32).getLsbD k.val = (0x4300#16).getLsbD k.val := by decide
  rw [h1 ⟨i, hi⟩, h2 ⟨i, hi⟩]
  simp [hi, Bool.and_comm]

private theorem bit_or_43004300_hi (u : BitVec 32) :
    hiHalf16 ((u &&& 0x00FF00FF#32) ||| 0x43004300#32) =
    (extractByte u ⟨2, by decide⟩).setWidth 16 ||| 0x4300#16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [hiHalf16, extractByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_or,
    BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  have h1 : ∀ k : Fin 16, (0x00FF00FF#32).getLsbD (16 + k.val) = decide (k.val < 8) := by decide
  have h2 : ∀ k : Fin 16, (0x43004300#32).getLsbD (16 + k.val) = (0x4300#16).getLsbD k.val := by decide
  rw [h1 ⟨i, hi⟩, h2 ⟨i, hi⟩]
  simp [hi, Bool.and_comm]

private theorem bit_or_43004300_odd_lo (u : BitVec 32) :
    loHalf16 (unpackOddBF16 u) = (extractByte u ⟨1, by decide⟩).setWidth 16 ||| 0x4300#16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [unpackOddBF16, loHalf16, extractByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_or,
    BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  have h1 : ∀ k : Fin 16, (0x00FF00FF#32).getLsbD k.val = decide (k.val < 8) := by decide
  have h2 : ∀ k : Fin 16, (0x43004300#32).getLsbD k.val = (0x4300#16).getLsbD k.val := by decide
  rw [h1 ⟨i, hi⟩, h2 ⟨i, hi⟩]
  simp [hi, Bool.and_comm]

private theorem bit_or_43004300_odd_hi (u : BitVec 32) :
    hiHalf16 (unpackOddBF16 u) = (extractByte u ⟨3, by decide⟩).setWidth 16 ||| 0x4300#16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [unpackOddBF16, hiHalf16, extractByte, BitVec.getLsbD_setWidth, BitVec.getLsbD_or,
    BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  have h1 : ∀ k : Fin 16, (0x00FF00FF#32).getLsbD (16 + k.val) = decide (k.val < 8) := by decide
  have h2 : ∀ k : Fin 16, (0x43004300#32).getLsbD (16 + k.val) = (0x4300#16).getLsbD k.val := by decide
  rw [h1 ⟨i, hi⟩, h2 ⟨i, hi⟩]
  have h24 : 8 + (16 + i) = 24 + i := by omega
  rw [h24]
  simp [hi, Bool.and_comm]

/-- Complete 4-lane end-to-end exact BF16 decode theorem for `biasedWeightsSWAR` via `| 0x43004300u`:
    for ALL `u : BitVec 32`, all four decoded BF16 values equal `biasedWeightByte(byte_k) + 128`
    with ZERO rounding error (`even -> lanes 0, 2`; `odd -> lanes 1, 3`). -/
theorem bf16_dual_lane_pack_exact (u : BitVec 32) :
    let w := biasedWeightsSWAR u
    bf16ExactNat (loHalf16 (unpackEvenBF16 w)) = biasedWeightByte (extractByte u ⟨0, by decide⟩) + 128 ∧
    bf16ExactNat (loHalf16 (unpackOddBF16 w))  = biasedWeightByte (extractByte u ⟨1, by decide⟩) + 128 ∧
    bf16ExactNat (hiHalf16 (unpackEvenBF16 w)) = biasedWeightByte (extractByte u ⟨2, by decide⟩) + 128 ∧
    bf16ExactNat (hiHalf16 (unpackOddBF16 w))  = biasedWeightByte (extractByte u ⟨3, by decide⟩) + 128 := by
  intro w
  have hl0 : (extractByte w ⟨0, by decide⟩).toNat ≤ 109 := biasedWeightsSWAR_lanes_le_109 u ⟨0, by decide⟩
  have hl1 : (extractByte w ⟨1, by decide⟩).toNat ≤ 109 := biasedWeightsSWAR_lanes_le_109 u ⟨1, by decide⟩
  have hl2 : (extractByte w ⟨2, by decide⟩).toNat ≤ 109 := biasedWeightsSWAR_lanes_le_109 u ⟨2, by decide⟩
  have hl3 : (extractByte w ⟨3, by decide⟩).toNat ≤ 109 := biasedWeightsSWAR_lanes_le_109 u ⟨3, by decide⟩
  have he0 : (extractByte w ⟨0, by decide⟩).toNat = biasedWeightByte (extractByte u ⟨0, by decide⟩) :=
    biasedWeightsSWAR_lane_toNat_eq u ⟨0, by decide⟩
  have he1 : (extractByte w ⟨1, by decide⟩).toNat = biasedWeightByte (extractByte u ⟨1, by decide⟩) :=
    biasedWeightsSWAR_lane_toNat_eq u ⟨1, by decide⟩
  have he2 : (extractByte w ⟨2, by decide⟩).toNat = biasedWeightByte (extractByte u ⟨2, by decide⟩) :=
    biasedWeightsSWAR_lane_toNat_eq u ⟨2, by decide⟩
  have he3 : (extractByte w ⟨3, by decide⟩).toNat = biasedWeightByte (extractByte u ⟨3, by decide⟩) :=
    biasedWeightsSWAR_lane_toNat_eq u ⟨3, by decide⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold unpackEvenBF16; rw [bit_or_43004300_lo]
    have hp := (bf16_or_4300_exact_piecewise (extractByte w ⟨0, by decide⟩)).2.2.1 (by omega)
    rw [hp, he0]; omega
  · rw [bit_or_43004300_odd_lo]
    have hp := (bf16_or_4300_exact_piecewise (extractByte w ⟨1, by decide⟩)).2.2.1 (by omega)
    rw [hp, he1]; omega
  · unfold unpackEvenBF16; rw [bit_or_43004300_hi]
    have hp := (bf16_or_4300_exact_piecewise (extractByte w ⟨2, by decide⟩)).2.2.1 (by omega)
    rw [hp, he2]; omega
  · rw [bit_or_43004300_odd_hi]
    have hp := (bf16_or_4300_exact_piecewise (extractByte w ⟨3, by decide⟩)).2.2.1 (by omega)
    rw [hp, he3]; omega

/-- Contrast theorem for IEEE-754 FP16 `| 0x6400` (`moe_trellis.h:132`):
    Because `exp(0x6400) = 25` is ODD (bit 10 is already 1), exactness holds iff `x <= 1023`,
    and `x in [1024, 2047]` suffers modulo-1024 bit-absorption wraparound (`first break at x = 1024 -> 0`),
    contrasting with BF16 `0x4300` (`exp = 134` even -> exact up to `128`, binade doubling at `129`). -/
def fp16Exp (bits : BitVec 16) : Nat := (bits.toNat / 1024) % 32
def fp16Mant (bits : BitVec 16) : Nat := bits.toNat % 1024
def fp16ExactNat (bits : BitVec 16) : Nat := (1024 + fp16Mant bits) * (2 ^ (fp16Exp bits - 25))

theorem fp16_or_6400_exact_iff (x : BitVec 11) :
    fp16ExactNat (x.setWidth 16 ||| 0x6400#16) - 1024 = x.toNat ↔ x.toNat ≤ 1023 := by
  have hpacked : (x.setWidth 16 ||| 0x6400#16).toNat = 0x6400 + x.toNat % 1024 := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [BitVec.toNat_or, BitVec.toNat_setWidth, Nat.testBit_or]
    have hxlt : x.toNat < 2048 := x.isLt
    have hze : x.toNat % 2 ^ 16 = x.toNat := Nat.mod_eq_of_lt (by omega)
    have h64 : (0x6400#16).toNat = 0x6400 := by decide
    rw [hze, h64]
    have hmod_lt : x.toNat % 1024 < 2 ^ 10 := Nat.mod_lt _ (by omega)
    have hadd : (0x6400 : Nat) + x.toNat % 1024 = 2 ^ 10 * 25 + x.toNat % 1024 := by omega
    have h64s : (0x6400 : Nat) = 2 ^ 10 * 25 + 0 := by decide
    rw [hadd, Nat.testBit_two_pow_mul_add 25 hmod_lt i]
    by_cases hi : i < 10
    · rw [h64s, Nat.testBit_two_pow_mul_add 25 (by omega) i]
      have h1024 : (1024 : Nat) = 2 ^ 10 := by decide
      rw [h1024, Nat.testBit_mod_two_pow]
      simp [hi]
    · by_cases hi10 : i = 10
      · subst hi10
        have h64_10 : (0x6400 : Nat).testBit 10 = true := by decide
        have h25_0 : (25 : Nat).testBit 0 = true := by decide
        simp [h64_10, h25_0]
      · have hi11 : 11 ≤ i := by omega
        have hx_hi : x.toNat.testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hxlt (Nat.pow_le_pow_right (n := 2) (by decide) hi11))
        rw [hx_hi, Bool.false_or, h64s, Nat.testBit_two_pow_mul_add 25 (by omega) i]
        simp [hi]
  have hexp : fp16Exp (x.setWidth 16 ||| 0x6400#16) = 25 := by
    unfold fp16Exp; rw [hpacked]; omega
  have hmant : fp16Mant (x.setWidth 16 ||| 0x6400#16) = x.toNat % 1024 := by
    unfold fp16Mant; rw [hpacked]; omega
  have hval : fp16ExactNat (x.setWidth 16 ||| 0x6400#16) = 1024 + x.toNat % 1024 := by
    unfold fp16ExactNat; rw [hexp, hmant]; simp
  rw [hval]
  have hxlt : x.toNat < 2048 := x.isLt
  constructor
  · intro h; omega
  · intro h; omega

theorem fp16_or_6400_first_break_1024 :
    fp16ExactNat ((1024#11).setWidth 16 ||| 0x6400#16) - 1024 = 0 := by decide

/-- `trellis_store_permuted` (`moe_trellis.h:13`) is an exact involution swapping residues `1 ↔ 2 mod 4`. -/
def storePermuted (lane : BitVec 32) : BitVec 32 :=
  (lane &&& ~~~3#32) ||| ((lane &&& 1#32) <<< 1) ||| ((lane >>> 1) &&& 1#32)

theorem storePermuted_involutive (lane : BitVec 32) :
    storePermuted (storePermuted lane) = lane := by
  have hnot3 : ~~~3#32 = 0xFFFFFFFC#32 := by decide
  have hfc : ∀ k : Fin 32, (0xFFFFFFFC#32).getLsbD k.val = decide (2 ≤ k.val) := by decide
  have h1 : ∀ k : Fin 32, (1#32).getLsbD k.val = decide (k.val = 0) := by decide
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [storePermuted, hnot3, BitVec.getLsbD_or, BitVec.getLsbD_and,
    BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight]
  match i with
  | 0 =>
    rw [hfc ⟨0, hi⟩, h1 ⟨0, hi⟩, hfc ⟨1, by omega⟩, h1 ⟨1, by omega⟩]
    simp
  | 1 =>
    rw [hfc ⟨1, hi⟩, h1 ⟨1, hi⟩, hfc ⟨0, by omega⟩, h1 ⟨0, by omega⟩]
    simp
  | n + 2 =>
    have hge2 : 2 ≤ n + 2 := by omega
    have hne0 : ¬ (n + 2 = 0) := by omega
    rw [hfc ⟨n + 2, hi⟩, h1 ⟨n + 2, hi⟩]
    simp only [hge2, hne0, decide_true, decide_false, Bool.and_true, Bool.and_false, Bool.or_false]
    simp [hi]

/-- Bitwise residue action of `storePermuted`: low bits `0 ↔ 1` are exchanged
    (hence residues `1 ↔ 2 mod 4`, while `0` and `3` are fixed) and every high bit `i >= 2` is preserved. -/
theorem storePermuted_mod4_bit_action (lane : BitVec 32) :
    (storePermuted lane).getLsbD 0 = lane.getLsbD 1 ∧
    (storePermuted lane).getLsbD 1 = lane.getLsbD 0 ∧
    ∀ i : Nat, 2 ≤ i → (storePermuted lane).getLsbD i = lane.getLsbD i := by
  have hnot3 : ~~~3#32 = 0xFFFFFFFC#32 := by decide
  have hfc : ∀ k : Fin 32, (0xFFFFFFFC#32).getLsbD k.val = decide (2 ≤ k.val) := by decide
  have h1 : ∀ k : Fin 32, (1#32).getLsbD k.val = decide (k.val = 0) := by decide
  unfold storePermuted
  simp only [hnot3, BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight]
  constructor
  · simp
  · constructor
    · simp
    · intro i hi
      by_cases hi32 : i < 32
      · rw [hfc ⟨i, hi32⟩, h1 ⟨i, hi32⟩]
        have hne : ¬ i = 0 := by omega
        have hne1 : ¬ i - 1 = 0 := by omega
        simp [hi, hne, hne1, hi32]
      · have hge : 32 ≤ i := Nat.le_of_not_lt hi32
        have hz : lane.getLsbD i = false := BitVec.getLsbD_of_ge _ _ hge
        simp [hi32, hz]
        intro _
        omega

/-! ## Section 4: Sloane `Had.16.3` Orthogonality, Parseval, & Composed Trellis Lattice -/

abbrev Vec4  := Fin 4 → Int
abbrev Vec16 := Fin 16 → Int
abbrev Mat16 := Fin 16 → Vec16

def g0 : Fin 4 := ⟨0, by decide⟩
def g1 : Fin 4 := ⟨1, by decide⟩
def g2 : Fin 4 := ⟨2, by decide⟩
def g3 : Fin 4 := ⟨3, by decide⟩

def f0  : Fin 16 := ⟨0,  by decide⟩
def f1  : Fin 16 := ⟨1,  by decide⟩
def f2  : Fin 16 := ⟨2,  by decide⟩
def f3  : Fin 16 := ⟨3,  by decide⟩
def f4  : Fin 16 := ⟨4,  by decide⟩
def f5  : Fin 16 := ⟨5,  by decide⟩
def f6  : Fin 16 := ⟨6,  by decide⟩
def f7  : Fin 16 := ⟨7,  by decide⟩
def f8  : Fin 16 := ⟨8,  by decide⟩
def f9  : Fin 16 := ⟨9,  by decide⟩
def f10 : Fin 16 := ⟨10, by decide⟩
def f11 : Fin 16 := ⟨11, by decide⟩
def f12 : Fin 16 := ⟨12, by decide⟩
def f13 : Fin 16 := ⟨13, by decide⟩
def f14 : Fin 16 := ⟨14, by decide⟩
def f15 : Fin 16 := ⟨15, by decide⟩

def sum4 (f : Fin 4 → Int) : Int :=
  f g0 + f g1 + f g2 + f g3

def sum16 (f : Fin 16 → Int) : Int :=
  f f0 + f f1 + f f2 + f f3 +
  f f4 + f f5 + f f6 + f f7 +
  f f8 + f f9 + f f10 + f f11 +
  f f12 + f f13 + f f14 + f f15

def dot16 (x y : Vec16) : Int := sum16 (fun j => x j * y j)
def normSq16 (x : Vec16) : Int := dot16 x x

def matVec16 (M : Fin 16 → Fin 16 → Int) (x : Vec16) : Vec16 :=
  fun r => sum16 (fun c => M r c * x c)

def transpose16 (M : Fin 16 → Fin 16 → Int) : Fin 16 → Fin 16 → Int :=
  fun r c => M c r

def matMul16 (A B : Fin 16 → Fin 16 → Int) : Fin 16 → Fin 16 → Int :=
  fun r c => sum16 (fun k => A r k * B k c)

def scaledId16 (s : Int) (r c : Fin 16) : Int :=
  if r = c then s else 0

def mod4Fin16 (i : Fin 16) : Fin 4 :=
  ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩

def mod4 (i : Fin 16) : Fin 4 := mod4Fin16 i

def phaseColSum16 (x : Vec16) (p : Fin 4) : Int :=
  sum16 (fun i => if mod4Fin16 i = p then x i else 0)

private theorem sum16_congr {f g : Fin 16 → Int} (h : ∀ j, f j = g j) : sum16 f = sum16 g := by
  unfold sum16
  rw [h f0, h f1, h f2, h f3, h f4, h f5, h f6, h f7,
      h f8, h f9, h f10, h f11, h f12, h f13, h f14, h f15]

private theorem sum16_scale (c : Int) (f : Fin 16 → Int) :
    sum16 (fun j => c * f j) = c * sum16 f := by
  unfold sum16
  simp only [Int.mul_add]

private theorem sum16_scale_right (f : Fin 16 → Int) (c : Int) :
    sum16 (fun j => f j * c) = sum16 f * c := by
  unfold sum16
  simp only [Int.add_mul]

private theorem sum16_add (f g : Fin 16 → Int) :
    sum16 (fun j => f j + g j) = sum16 f + sum16 g := by
  unfold sum16; dsimp only; omega

private theorem sum16_swap (f : Fin 16 → Fin 16 → Int) :
    sum16 (fun r => sum16 (fun c => f r c)) = sum16 (fun c => sum16 (fun r => f r c)) := by
  have hstep : ∀ g0 g1 : Fin 16 → Int,
      sum16 g0 + sum16 g1 = sum16 (fun c => g0 c + g1 c) := fun g0 g1 => (sum16_add g0 g1).symm
  change sum16 (fun c => f f0 c) + sum16 (fun c => f f1 c) + sum16 (fun c => f f2 c) + sum16 (fun c => f f3 c) +
         sum16 (fun c => f f4 c) + sum16 (fun c => f f5 c) + sum16 (fun c => f f6 c) + sum16 (fun c => f f7 c) +
         sum16 (fun c => f f8 c) + sum16 (fun c => f f9 c) + sum16 (fun c => f f10 c) + sum16 (fun c => f f11 c) +
         sum16 (fun c => f f12 c) + sum16 (fun c => f f13 c) + sum16 (fun c => f f14 c) + sum16 (fun c => f f15 c) =
         sum16 (fun c => sum16 (fun r => f r c))
  repeat rw [hstep]
  rfl

private theorem sum16_delta (r : Fin 16) (s : Int) (x : Vec16) :
    sum16 (fun j => (if r = j then s else 0) * x j) = s * x r := by
  match r with
  | ⟨0, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨1, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨2, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨3, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨4, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨5, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨6, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨7, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨8, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨9, _⟩  => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨10, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨11, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨12, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨13, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨14, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨15, _⟩ => unfold sum16; simp [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
  | ⟨n + 16, h⟩ => exact absurd h (by omega)

private theorem dot16_matVec16_adj (M : Fin 16 → Fin 16 → Int) (x y : Vec16) :
    dot16 (matVec16 M x) y = dot16 x (matVec16 (transpose16 M) y) := by
  unfold dot16 matVec16 transpose16
  have h1 : sum16 (fun r => sum16 (fun c => M r c * x c) * y r) =
            sum16 (fun r => sum16 (fun c => (M r c * x c) * y r)) := by
    apply sum16_congr; intro r; rw [← sum16_scale_right]
  have h2 : sum16 (fun c => x c * sum16 (fun r => M r c * y r)) =
            sum16 (fun c => sum16 (fun r => x c * (M r c * y r))) := by
    apply sum16_congr; intro c; rw [← sum16_scale]
  rw [h1, h2, sum16_swap]
  apply sum16_congr; intro c
  apply sum16_congr; intro r
  rw [Int.mul_comm (M r c) (x c), Int.mul_assoc]

private theorem matVec16_compose_orthog (A B : Fin 16 → Fin 16 → Int) (s : Int)
    (hAB : ∀ r c, matMul16 A B r c = scaledId16 s r c) (x : Vec16) (r : Fin 16) :
    matVec16 A (matVec16 B x) r = s * x r := by
  change sum16 (fun k => A r k * sum16 (fun j => B k j * x j)) = s * x r
  have h1 : sum16 (fun k => A r k * sum16 (fun j => B k j * x j)) =
            sum16 (fun k => sum16 (fun j => (A r k * B k j) * x j)) := by
    apply sum16_congr; intro k; rw [← sum16_scale]
    apply sum16_congr; intro j; rw [Int.mul_assoc]
  rw [h1, sum16_swap]
  have h2 : sum16 (fun j => sum16 (fun k => (A r k * B k j) * x j)) =
            sum16 (fun j => (if r = j then s else 0) * x j) := by
    apply sum16_congr; intro j; rw [sum16_scale_right]
    change matMul16 A B r j * x j = scaledId16 s r j * x j
    rw [hAB r j]
  rw [h2, sum16_delta]

/-- Sloane Hall Class-III 16x16 Hadamard matrix `Had.16.3`. -/
def had163Mask (r : Fin 16) : Nat :=
  match r.val with
  | 0  => 0x0000 | 1  => 0xAAAA | 2  => 0xCCCC | 3  => 0x6666
  | 4  => 0xF0F0 | 5  => 0x5A5A | 6  => 0x3C3C | 7  => 0x9696
  | 8  => 0xFF00 | 9  => 0x17E8 | 10 => 0x8B74 | 11 => 0x639C
  | 12 => 0x2DD2 | 13 => 0xC53A | 14 => 0x59A6 | _  => 0xB14E

def had163Entry (r c : Fin 16) : Int :=
  if ((had163Mask r >>> c.val) &&& 1) == 1 then -1 else 1

def parity4 (n : Nat) : Bool :=
  xor (xor ((n &&& 1) != 0) ((n &&& 2) != 0)) (xor ((n &&& 4) != 0) ((n &&& 8) != 0))

def h16Entry (r c : Fin 16) : Int :=
  if parity4 (r.val &&& c.val) then -1 else 1

theorem Had163_orthog :
    ∀ r c : Fin 16, matMul16 had163Entry (transpose16 had163Entry) r c = scaledId16 16 r c := by
  decide

theorem Had163_orthog_left :
    ∀ r c : Fin 16, matMul16 (transpose16 had163Entry) had163Entry r c = scaledId16 16 r c := by
  decide

theorem H16_orthog :
    ∀ r c : Fin 16, matMul16 h16Entry (transpose16 h16Entry) r c = scaledId16 16 r c := by
  decide

theorem H16_symm : ∀ r c : Fin 16, h16Entry r c = h16Entry c r := by
  decide

theorem Had163_ne_H16 : had163Entry f9 f1 ≠ h16Entry f9 f1 := by
  decide

theorem Had163_not_symmetric : had163Entry f9 f1 ≠ had163Entry f1 f9 := by
  decide

theorem Had163_transpose_left_inv (x : Vec16) (r : Fin 16) :
    matVec16 (transpose16 had163Entry) (matVec16 had163Entry x) r = 16 * x r :=
  matVec16_compose_orthog (transpose16 had163Entry) had163Entry 16 Had163_orthog_left x r

theorem Had163_transpose_right_inv (x : Vec16) (r : Fin 16) :
    matVec16 had163Entry (matVec16 (transpose16 had163Entry) x) r = 16 * x r :=
  matVec16_compose_orthog had163Entry (transpose16 had163Entry) 16 Had163_orthog x r

theorem Had163_inner_scale16 (x y : Vec16) :
    dot16 (matVec16 had163Entry x) (matVec16 had163Entry y) = 16 * dot16 x y := by
  rw [dot16_matVec16_adj]
  have htr : matVec16 (transpose16 had163Entry) (matVec16 had163Entry y) = fun r => 16 * y r := by
    funext r; exact Had163_transpose_left_inv y r
  rw [htr]
  unfold dot16
  have hmul : sum16 (fun j => x j * (16 * y j)) = sum16 (fun j => 16 * (x j * y j)) := by
    apply sum16_congr; intro j; rw [Int.mul_left_comm]
  rw [hmul, sum16_scale]

theorem Had163_parseval_norm_sq (x : Vec16) :
    normSq16 (matVec16 had163Entry x) = 16 * normSq16 x :=
  Had163_inner_scale16 x x

theorem Had163_transpose_parseval_norm_sq (x : Vec16) :
    normSq16 (matVec16 (transpose16 had163Entry) x) = 16 * normSq16 x := by
  unfold normSq16
  rw [dot16_matVec16_adj]
  have htr : matVec16 (transpose16 (transpose16 had163Entry)) (matVec16 (transpose16 had163Entry) x) =
      fun r => 16 * x r := by
    funext r
    exact matVec16_compose_orthog had163Entry (transpose16 had163Entry) 16 Had163_orthog x r
  rw [htr]
  unfold dot16
  have hmul : sum16 (fun j => x j * (16 * x j)) = sum16 (fun j => 16 * (x j * x j)) := by
    apply sum16_congr; intro j; rw [Int.mul_left_comm]
  rw [hmul, sum16_scale]

/-- Exact Euclidean Distortion Isometry composing `Had.16.3` with any quantized Trellis lattice
    vector `q : Vec16`: `||Had.16.3^T q - 16 w||^2 = 16 ||q - Had.16.3 w||^2`. -/
theorem Had163_trellis_distortion_isometry (w q : Vec16) :
    normSq16 (fun i => matVec16 (transpose16 had163Entry) q i - 16 * w i) =
    16 * normSq16 (fun i => q i - matVec16 had163Entry w i) := by
  have hlin : (fun i => matVec16 (transpose16 had163Entry) q i - 16 * w i) =
      matVec16 (transpose16 had163Entry) (fun j => q j - matVec16 had163Entry w j) := by
    funext i
    have hinv := Had163_transpose_left_inv w i
    rw [← hinv]
    change sum16 (fun c => transpose16 had163Entry i c * q c) -
           sum16 (fun c => transpose16 had163Entry i c * matVec16 had163Entry w c) =
           sum16 (fun c => transpose16 had163Entry i c * (q c - matVec16 had163Entry w c))
    have hsub : sum16 (fun c => transpose16 had163Entry i c * (q c - matVec16 had163Entry w c)) =
        sum16 (fun c => transpose16 had163Entry i c * q c +
                        -(transpose16 had163Entry i c * matVec16 had163Entry w c)) := by
      apply sum16_congr; intro c; rw [Int.mul_sub, Int.sub_eq_add_neg]
    rw [hsub, sum16_add]
    have hneg : sum16 (fun c => -(transpose16 had163Entry i c * matVec16 had163Entry w c)) =
        -sum16 (fun c => transpose16 had163Entry i c * matVec16 had163Entry w c) := by
      unfold sum16; dsimp only; omega
    rw [hneg, Int.sub_eq_add_neg]
  rw [hlin, Had163_transpose_parseval_norm_sq]

def trellisBF (b : Fin 16 → BitVec 8) (i : Fin 16) : Nat :=
  bf16ExactNat ((b i).zeroExtend 16 ||| 0x4300#16)

def trellisQ (b : Fin 16 → BitVec 8) (c : Fin 4 → Int) (sc : Int) (i : Fin 16) : Int :=
  sc * (Int.ofNat (b i).toNat - 54) + c (mod4 i)

/-- Exact 4-phase column-sum bias correction identity for `| 0x4300` BF16 shifted Trellis weights
    (`moe_trellis.h:16-18, 125-150`, with `182 = 54 + 128`). -/
theorem trellis_bf16_bias_correction_exact
    (b : Fin 16 → BitVec 8) (hb : ∀ i, (b i).toNat ≤ 109)
    (c : Fin 4 → Int) (sc : Int) (x : Vec16) :
    dot16 (trellisQ b c sc) x =
    sc * dot16 (fun i => Int.ofNat (trellisBF b i)) x +
      sum4 (fun p => (c p - 182 * sc) * phaseColSum16 x p) := by
  have hbf : ∀ i : Fin 16,
      Int.ofNat (bf16ExactNat ((b i).setWidth 16 ||| 0x4300#16)) = Int.ofNat (b i).toNat + 128 := by
    intro i
    have hle : (b i).toNat ≤ 128 := Nat.le_trans (hb i) (by decide)
    have hp := (bf16_or_4300_exact_piecewise (b i)).2.2.1 hle
    rw [hp]
    change ((128 + (b i).toNat : Nat) : Int) = ((b i).toNat : Int) + 128
    omega
  have hterm : ∀ (bi xi ci : Int),
      (sc * (bi - 54) + ci) * xi = sc * ((bi + 128) * xi) + (ci - 182 * sc) * xi := by
    intro bi xi ci
    have h1 : (sc * (bi - 54) + ci) * xi = (sc * bi - 54 * sc + ci) * xi := by
      have hm : sc * (bi - 54) = sc * bi - sc * 54 := Int.mul_sub sc bi 54
      have hc : sc * 54 = 54 * sc := Int.mul_comm sc 54
      rw [hm, hc]
    have h2 : sc * ((bi + 128) * xi) = (sc * bi + 128 * sc) * xi := by
      rw [← Int.mul_assoc, Int.mul_add, Int.mul_comm sc 128]
    rw [h1, h2, ← Int.add_mul]
    have hcoeff : sc * bi - 54 * sc + ci = sc * bi + 128 * sc + (ci - 182 * sc) := by omega
    rw [hcoeff]
  have hm0 : mod4Fin16 f0 = g0 := rfl
  have hm1 : mod4Fin16 f1 = g1 := rfl
  have hm2 : mod4Fin16 f2 = g2 := rfl
  have hm3 : mod4Fin16 f3 = g3 := rfl
  have hm4 : mod4Fin16 f4 = g0 := rfl
  have hm5 : mod4Fin16 f5 = g1 := rfl
  have hm6 : mod4Fin16 f6 = g2 := rfl
  have hm7 : mod4Fin16 f7 = g3 := rfl
  have hm8 : mod4Fin16 f8 = g0 := rfl
  have hm9 : mod4Fin16 f9 = g1 := rfl
  have hm10 : mod4Fin16 f10 = g2 := rfl
  have hm11 : mod4Fin16 f11 = g3 := rfl
  have hm12 : mod4Fin16 f12 = g0 := rfl
  have hm13 : mod4Fin16 f13 = g1 := rfl
  have hm14 : mod4Fin16 f14 = g2 := rfl
  have hm15 : mod4Fin16 f15 = g3 := rfl
  have hps0 : phaseColSum16 x g0 = x f0 + x f4 + x f8 + x f12 := by
    unfold phaseColSum16 sum16; dsimp only
    rw [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, hm8, hm9, hm10, hm11, hm12, hm13, hm14, hm15]
    simp only [show g1 ≠ g0 from by decide, show g2 ≠ g0 from by decide, show g3 ≠ g0 from by decide,
      ↓reduceIte, Int.add_zero]
  have hps1 : phaseColSum16 x g1 = x f1 + x f5 + x f9 + x f13 := by
    unfold phaseColSum16 sum16; dsimp only
    rw [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, hm8, hm9, hm10, hm11, hm12, hm13, hm14, hm15]
    simp only [show g0 ≠ g1 from by decide, show g2 ≠ g1 from by decide, show g3 ≠ g1 from by decide,
      ↓reduceIte, Int.add_zero, Int.zero_add]
  have hps2 : phaseColSum16 x g2 = x f2 + x f6 + x f10 + x f14 := by
    unfold phaseColSum16 sum16; dsimp only
    rw [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, hm8, hm9, hm10, hm11, hm12, hm13, hm14, hm15]
    simp only [show g0 ≠ g2 from by decide, show g1 ≠ g2 from by decide, show g3 ≠ g2 from by decide,
      ↓reduceIte, Int.add_zero, Int.zero_add]
  have hps3 : phaseColSum16 x g3 = x f3 + x f7 + x f11 + x f15 := by
    unfold phaseColSum16 sum16; dsimp only
    rw [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, hm8, hm9, hm10, hm11, hm12, hm13, hm14, hm15]
    simp only [show g0 ≠ g3 from by decide, show g1 ≠ g3 from by decide, show g2 ≠ g3 from by decide,
      ↓reduceIte, Int.add_zero, Int.zero_add]
  unfold trellisQ trellisBF mod4
  unfold dot16 sum4 sum16
  dsimp only
  rw [hps0, hps1, hps2, hps3]
  simp only [hbf, hterm, Int.mul_add]
  rw [hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, hm8, hm9, hm10, hm11, hm12, hm13, hm14, hm15]
  omega

/-- End-to-end exact algebraic composition of `Had.16.3` activation rotation, `| 0x4300` BF16
    Trellis weight unpacking, and 4-phase `column_sums` correction: zero algebraic discrepancy. -/
theorem Had163_trellis_bf16_end_to_end_dot
    (b : Fin 16 → BitVec 8) (hb : ∀ i, (b i).toNat ≤ 109)
    (c : Fin 4 → Int) (sc : Int) (a : Vec16) :
    let q : Vec16 := trellisQ b c sc
    let xRot : Vec16 := matVec16 had163Entry a
    sc * dot16 (fun i => Int.ofNat (trellisBF b i)) xRot +
      sum4 (fun p => (c p - 182 * sc) * phaseColSum16 xRot p) =
    dot16 (matVec16 (transpose16 had163Entry) q) a := by
  intro q xRot
  rw [← trellis_bf16_bias_correction_exact b hb c sc xRot]
  have hadj := dot16_matVec16_adj (transpose16 had163Entry) q a
  have hsym : transpose16 (transpose16 had163Entry) = had163Entry := rfl
  rw [hsym] at hadj
  exact hadj.symm

/-- Negative Control: flipping entry `(0, 0)` of `Had.16.3` breaks orthogonality. -/
def perturbedHad163 (r c : Fin 16) : Int :=
  if r = f0 ∧ c = f0 then -1 else had163Entry r c

theorem perturbed_Had163_not_orthog :
    ¬ (∀ r c : Fin 16, matMul16 perturbedHad163 (transpose16 perturbedHad163) r c = scaledId16 16 r c) := by
  intro h
  have h01 := h f0 f1
  have hne : matMul16 perturbedHad163 (transpose16 perturbedHad163) f0 f1 ≠ scaledId16 16 f0 f1 := by
    decide
  exact hne h01

end UzuFeistelBraid
