import ConstrainedGrpoProjection.VecAlgebra

namespace Projection

/-- Net reward in hundredths at unit price 1/100. -/
def net100 (q cost : Int) := 100*q - cost

/-- Twice the centred first entry of a pair, in the input units. -/
def centre2 (x y : Int) := 2*x - (x+y)

def shortA := centre2 (net100 0 10) (net100 0 60)
def longA := centre2 (net100 0 60) (net100 0 10)

theorem brevity_flip :
    4*shortA = 200 ∧ 4*longA = -200 ∧ 0 < shortA := by decide

def clip (x : Int) := if x ≤ 0 then x else 0

theorem clip_breaks_centring :
    shortA + longA = 0 ∧ clip shortA + clip longA ≠ 0 := by decide

theorem recenter_wrong_positive :
    clip shortA = 0 ∧ 0 < centre2 (clip shortA) (clip longA) := by decide

theorem costly_correct :
    (100:Int) < 150 ∧ net100 1 150 < 0 := by decide

/-- Compare a wrong reward with the group mean after clearing the group size. -/
theorem binary_hinge_safe {n : Nat} (r : Row n) (nn : ∀ j, 0 ≤ r j)
    (i : Fin n) (wrong : r i = 0) : Int.ofNat n * r i ≤ vecSum r := by
  rw [wrong, mulZ]
  exact sumNN nn

end Projection
