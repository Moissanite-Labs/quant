import ConstrainedGrpoProjection.Integer

namespace Projection
abbrev Row (n : Nat) := Fin n → Int
variable {n : Nat}

/-- Store feasible points inductively so uniqueness is literal equality. -/
inductive Vec : Nat → Type
  | nil : Vec 0
  | cons {n : Nat} : Int → Vec n → Vec (n+1)

def first {n : Nat} : Fin (n+1) := ⟨0,Nat.zero_lt_succ n⟩
def nextFin (i : Fin n) : Fin (n+1) := ⟨i.val+1,Nat.succ_lt_succ i.isLt⟩

def get : {n : Nat} → Vec n → Row n
  | _, .nil, i => nomatch i
  | _, .cons x _, ⟨0,_⟩ => x
  | _, .cons _ xs, ⟨k+1,h⟩ => get xs ⟨k,Nat.le_of_succ_le_succ h⟩

instance : CoeFun (Vec n) (fun _ => Row n) := ⟨get⟩

def tab : {n : Nat} → Row n → Vec n
  | 0, _ => .nil
  | _+1, f => .cons (f first) (tab (fun i => f (nextFin i)))

theorem getTab (f : Row n) (i : Fin n) : (tab f) i = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    match i with
    | ⟨0,_⟩ => rfl
    | ⟨k+1,h⟩ => exact ih (fun j => f (nextFin j)) ⟨k,Nat.le_of_succ_le_succ h⟩

theorem tabGet (x : Vec n) : tab (get x) = x := by
  induction x with
  | nil => rfl
  | cons a xs ih => exact congrArg (Vec.cons a) ih

theorem tabEq {f g : Row n} (h : ∀ i, f i = g i) : tab f = tab g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have e := ih (f := fun i => f (nextFin i)) (g := fun i => g (nextFin i)) (fun i => h _)
    exact (congrArg (fun v => Vec.cons v (tab (fun i => f (nextFin i)))) (h first)).trans
      (congrArg (Vec.cons (g first)) e)

theorem vecExt {x y : Vec n} (h : ∀ i, x i = y i) : x = y :=
  (tabGet x).symm.trans ((tabEq h).trans (tabGet y))

def vecSum : {n : Nat} → Row n → Int
  | 0, _ => 0
  | _+1, f => f first + vecSum (fun i => f (nextFin i))

theorem sumLe {f g : Row n} (h : ∀ i, f i ≤ g i) : vecSum f ≤ vecSum g := by
  induction n with
  | zero => exact reflLe 0
  | succ n ih =>
    exact addLe (h first)
      (ih (f := fun i => f (nextFin i)) (g := fun i => g (nextFin i)) (fun i => h _))

theorem sumEq {f g : Row n} (h : ∀ i, f i = g i) : vecSum f = vecSum g := by
  apply anti
  · exact sumLe (fun i => by rw [h]; exact reflLe _)
  · exact sumLe (fun i => by rw [h]; exact reflLe _)

theorem sumZero : vecSum (n := n) (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => exact (zAdd _).trans ih

theorem sumNN {f : Row n} (h : ∀ i, 0 ≤ f i) : 0 ≤ vecSum f := by
  have g := sumLe (f := fun _ => 0) h
  rw [sumZero] at g
  exact g

theorem termLe {f : Row n} (h : ∀ i, 0 ≤ f i) (i : Fin n) : f i ≤ vecSum f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    let tail : Row n := fun j => f (nextFin j)
    have ht : ∀ j, 0 ≤ tail j := fun j => h _
    change f i ≤ f first + vecSum tail
    match i with
    | ⟨0,_⟩ =>
      have g := shift (f first) (sumNN ht)
      rw [addZ] at g
      exact g
    | ⟨k+1,hk⟩ =>
      have g := addLe (h first) (ih ht ⟨k,Nat.le_of_succ_le_succ hk⟩)
      rw [zAdd] at g
      exact g

theorem sumAdd (f g : Row n) :
    vecSum (fun i => f i + g i) = vecSum f + vecSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change f first + g first + vecSum (fun i => f (nextFin i) + g (nextFin i)) =
      (f first + vecSum (fun i => f (nextFin i))) + (g first + vecSum (fun i => g (nextFin i)))
    rw [ih (fun i => f (nextFin i)) (fun i => g (nextFin i)), four]

theorem sumMul (c : Int) (f : Row n) : vecSum (fun i => c*f i) = c*vecSum f := by
  induction n with
  | zero => exact (mulZ c).symm
  | succ n ih =>
    exact (congrArg (fun x => c*f first + x) (ih (fun i => f (nextFin i)))).trans
      (mulAdd ..).symm

def diff (f g : Row n) : Row n := fun i => f i - g i
def scale (d : Int) (a : Row n) : Row n := fun i => d*a i
def dot (f g : Row n) := vecSum (fun i => f i * g i)
def normSq (f : Row n) := dot f f

theorem sumDiff (f g : Row n) : vecSum (diff f g) = vecSum f - vecSum g := by
  have e (x : Int) : -x = (-1)*x := by rw [negMul, mulC, mulOne]
  change vecSum (fun i => f i + -g i) = vecSum f + -vecSum g
  rw [sumAdd, sumEq (f := fun i => -g i) (g := fun i => (-1)*g i) (fun i => e _),
    sumMul, ← e]

theorem expandScalar (x y : Int) :
    (x+y)*(x+y) = x*x+y*y+2*(x*y) := by
  rw [addMul, mulAdd, mulAdd, mulC y x, addC (x*y) (y*y), four]
  change _ = _ + (1+1)*(x*y)
  rw [addMul, mulC 1, mulOne]

theorem norm_expansion (a z y : Row n) :
    normSq (diff a y) = normSq (diff a z) + normSq (diff z y) +
      2 * dot (diff a z) (diff z y) := by
  unfold normSq dot
  rw [← sumMul, ← sumAdd, ← sumAdd]
  apply sumEq
  intro i
  rw [← expandScalar]
  have e : diff a z i + diff z y i = diff a y i := by
    change a i-z i+(z i + -y i) = _
    rw [← addA, restore]
    rfl
  rw [e]

end Projection
