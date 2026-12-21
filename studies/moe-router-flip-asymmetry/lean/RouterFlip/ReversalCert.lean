import RouterFlip.RouterCliff

namespace RouterFlip
set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

-- State numerators over 64. The fourth coordinate stays exactly one.
structure State where
  x : Int
  y : Int
  z : Int

inductive Mode where
  | exactQ | coarse | fine
open Mode

def sample (i : Nat) : State :=
  ⟨2 * (Int.ofNat (i*37%257) - 128), if i%2 = 0 then 7 else 12,
   4 * (Int.ofNat (i*53%81) - 40)⟩

def grid (s x : Int) := ((x + s/2) / s) * s

def quant : Mode → Int → Int
  | exactQ, x => x
  | coarse, x => grid 16 x
  | fine, x => grid 16 x + grid 4 (x - grid 16 x)

def project (m : Mode) (s : State) : State :=
  ⟨quant m s.x, quant m s.y, quant m s.z⟩

-- Resolve ties in increasing index order.
def winner (s : State) : Nat :=
  let a := 4*s.x
  let b := a + 8*s.y - 32
  let c := -8*s.z - 25600
  let d := 8*s.z - 25600
  if a ≥ b && a ≥ c && a ≥ d then 0
  else if b ≥ c && b ≥ d then 1
  else if c ≥ d then 2 else 3

def expert (j : Nat) (s : State) : State :=
  ⟨s.x + (if j = 0 then 256 else if j = 1 then -256 else 0), 7, s.z⟩

def run (m : Mode) (i : Nat) : Nat → State × List Nat
  | 0 => (sample i, [])
  | l+1 =>
    let prev := run m i l
    let s := project m prev.1
    let j := winner s
    (expert j s, j :: prev.2)

def distance (s t : State) :=
  (s.x-t.x).natAbs + (s.y-t.y).natAbs + (s.z-t.z).natAbs

def count (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i+1 => count f i + f i

def matchesAt (a b : Mode) (l : Nat) :=
  count (fun i => if (run a i l).2 == (run b i l).2 then 1 else 0) 100

-- Divide totals by 6400 for ensemble means.
def divergence (a b : Mode) (l : Nat) :=
  count (fun i => distance (run a i l).1 (run b i l).1) 100

theorem coarseRoute : (run coarse 0 6).2 = [0,0,0,0,0,0] := by decide
theorem fineRoute : (run fine 0 6).2 = [1,1,1,1,1,1] := by decide
theorem delayedFlip : (run coarse 1 2).2 = [0,1] ∧ (run fine 1 2).2 = [1,1] := by decide

theorem depth1 : matchesAt fine coarse 1 = 50 ∧
    divergence fine coarse 1 = 26204 := by decide +kernel

theorem depth2 : matchesAt fine coarse 2 = 0 ∧
    divergence fine coarse 2 = 77236 := by decide +kernel

theorem depth3 : matchesAt fine coarse 3 = 0 ∧
    divergence fine coarse 3 = 128436 := by decide +kernel

theorem depth4 : matchesAt fine coarse 4 = 0 ∧
    divergence fine coarse 4 = 179636 := by decide +kernel

theorem depth5 : matchesAt fine coarse 5 = 0 ∧
    divergence fine coarse 5 = 230836 := by decide +kernel

theorem depth6 : matchesAt fine coarse 6 = 0 ∧
    divergence fine coarse 6 = 282036 := by decide +kernel

theorem depth7 : matchesAt fine coarse 7 = 0 ∧
    divergence fine coarse 7 = 333236 := by decide +kernel

theorem depth8 : matchesAt fine coarse 8 = 0 ∧
    divergence fine coarse 8 = 384436 := by decide +kernel

theorem symmetricCoarse : matchesAt coarse coarse 6 = 100 ∧
    divergence coarse coarse 6 = 0 := by decide +kernel

theorem symmetricFine : matchesAt fine fine 6 = 100 ∧
    divergence fine fine 6 = 0 := by decide +kernel

theorem trueErrors : divergence exactQ coarse 6 = 282122 ∧
    divergence exactQ fine 6 = 86 := by decide +kernel

theorem reversal :
    matchesAt fine coarse 6 < matchesAt coarse coarse 6 ∧
    matchesAt fine coarse 6 < matchesAt fine fine 6 ∧
    divergence coarse coarse 6 < divergence fine coarse 6 ∧
    divergence fine fine 6 < divergence fine coarse 6 ∧
    3 * divergence exactQ fine 6 < divergence exactQ coarse 6 ∧
    divergence exactQ fine 6 < divergence exactQ coarse 6 := by
  rw [depth6.1, depth6.2, symmetricCoarse.1, symmetricCoarse.2,
      symmetricFine.1, symmetricFine.2, trueErrors.1, trueErrors.2]
  decide

def grows (i j : Nat) :=
  matchesAt fine coarse j ≤ matchesAt fine coarse i ∧
  divergence fine coarse i < divergence fine coarse j

theorem cascade :
    grows 1 2 ∧ grows 2 3 ∧ grows 3 4 ∧ grows 4 5 ∧
    grows 5 6 ∧ grows 6 7 ∧ grows 7 8 := by
  unfold grows
  rw [depth1.1, depth1.2, depth2.1, depth2.2, depth3.1, depth3.2, depth4.1, depth4.2,
      depth5.1, depth5.2, depth6.1, depth6.2, depth7.1, depth7.2, depth8.1, depth8.2]
  decide
