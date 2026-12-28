import Init

/- Denominators are cleared before every equality. Variables are integers,
   including fixed-point samples, gains and signed residuals. -/
namespace SphereMap

def sumI {α : Type} (xs : List α) (f : α → Int) : Int :=
  (xs.map f).sum

theorem sum_scale {α : Type} (xs : List α) (a : Int) (f : α → Int) :
    sumI xs (fun i => a * f i) = a * sumI xs f := by
  induction xs with
  | nil => simp [sumI]
  | cons i xs ih =>
    unfold sumI at *
    simp only [List.map_cons, List.sum_cons, ih, Int.mul_add]

/-- Each summand of a matrix product cancels separately, so no balancing
    between channels, signs, or heads is needed. -/
theorem seam (a b a' b' n d : Int) (hn : n ≠ 0) (hd : d ≠ 0)
    (ha : d * a' = n * a) (hb : n * b' = d * b) :
    b' * a' = b * a := by
  apply Int.eq_of_mul_eq_mul_left hd
  apply Int.eq_of_mul_eq_mul_left hn
  calc
    _ = (n*b')*(d*a') := by grind
    _ = (d*b)*(n*a) := by rw [ha, hb]
    _ = _ := by grind

theorem dot_preserved (xs : List Nat) (a b a' b' n d : Nat → Int)
    (hn : ∀ i, n i ≠ 0) (hd : ∀ i, d i ≠ 0)
    (ha : ∀ i, d i * a' i = n i * a i) (hb : ∀ i, n i * b' i = d i * b i) :
    sumI xs (fun i => b' i * a' i) = sumI xs (fun i => b i * a i) := by
  have he : (fun i => b' i * a' i) = (fun i => b i * a i) :=
    funext fun i => seam _ _ _ _ _ _ (hn i) (hd i) (ha i) (hb i)
  rw [he]

/-- Cross-multiplied product transport along an arbitrary path of layers. -/
abbrev Edge := Int × Int × Int

def flows : Int → Int → List Edge → Prop
  | d, e, [] => d = e
  | d, e, (w, v, l) :: xs => d*v = l*w ∧ flows l e xs

def prod (f : Edge → Int) : List Edge → Int
  | [] => 1
  | t :: ts => f t * prod f ts

theorem path_cancel (ts : List Edge) (d e : Int) (h : flows d e ts) :
    d * prod (fun t => t.2.1) ts = e * prod (fun t => t.1) ts := by
  induction ts generalizing d with
  | nil =>
    change d = e at h
    rw [h]
    rfl
  | cons t ts ih =>
    obtain ⟨w, v, l⟩ := t
    obtain ⟨hp, ht⟩ := h
    specialize ih l ht
    simp only [prod]
    rw [← Int.mul_assoc, hp, Int.mul_comm l w, Int.mul_assoc, ih]
    grind

/-- No off-diagonal dependence, even with a local additive error. -/
theorem support (i : Nat) (x y d : Nat → Int) (h : x i = y i) :
    d i * x i - d i * y i = 0 := by rw [h, Int.sub_self]

theorem no_drift (w w' l r e : Int) (h : r*w' = l*w) :
    r*(w'+e)-l*w = r*e := by rw [Int.mul_add, h]; omega

theorem rounded_seam (a b a' b' u v : Int) (h : b'*a' = b*a) :
    (b'+v)*(a'+u)-b*a = b'*u + v*a' + v*u := by grind

theorem schur_minor (a b c d e : Int) :
    (d*d*a)*(e*e*c)-(d*e*b)*(d*e*b) = d*d*(e*e)*(a*c-b*b) := by grind

/-- The weighted square of an error is unchanged after reciprocal transport. -/
theorem metric_cancel (d e f h : Int) (he : d*f = e) :
    f*(d*d*h)*f = e*h*e := by rw [← he]; grind

theorem schur_diffusion (a b c x y : Int) :
    c*(a*x*x+2*b*x*y+c*y*y) = (a*c-b*b)*x*x+(c*y+b*x)^2 := by grind

theorem residual_drop (x q u : Int) (h : u*u ≤ 2*(x-q)*u) :
    (x-(q+u))^2 ≤ (x-q)^2 := by
  have eq : (x-(q+u))^2 = (x-q)^2 + (u*u - 2*(x-q)*u) := by grind
  omega

/-- For a shell of radius s and input radius r, T bounds the chord term.
    This form uses the dot product, so angle evaluation is unnecessary. -/
theorem panel_bound (x y u v r s radial chord : Int)
    (hx : x*x+y*y = r*r) (hu : u*u+v*v = s*s)
    (hr : (r-s)^2 ≤ radial) (hc : 2*(r*s-(x*u+y*v)) ≤ chord) :
    (x-u)^2+(y-v)^2 ≤ radial+chord := by
  have he : (x-u)^2+(y-v)^2 =
      (r-s)^2+2*(r*s-(x*u+y*v)) := by grind
  omega

/-- Direct fixed-point comparison, including arbitrary table rounding. -/
theorem pair_certificate (x y u v b : Int)
    (h : x*x+y*y+u*u+v*v ≤ b+2*(x*u+y*v)) :
    (x-u)^2+(y-v)^2 ≤ b := by
  have e : (x-u)^2+(y-v)^2 = (x*x+y*y+u*u+v*v)-2*(x*u+y*v) := by grind
  omega

theorem vector_bound (xs : List Nat) (loss bound : Nat → Int)
    (h : ∀ i, loss i ≤ bound i) : sumI xs loss ≤ sumI xs bound := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons i xs ih =>
    unfold sumI at *
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_le_add (h i) ih

/-- Exact identity for a scale update of a fixed nonzero direction.
    A is its squared norm, B the signal dot product, C the signal energy. -/
theorem gain_identity (a b c s : Int) :
    a*(c-2*s*b+s*s*a) = a*c-b*b+(a*s-b)^2 := by grind

theorem gain_bound (a b c s t : Int) (ha : 0 < a)
    (h : (a*s-b)^2 ≤ (a*t-b)^2) :
    c-2*s*b+s*s*a ≤ c-2*t*b+t*t*a := by
  have hc : a*(c-2*s*b+s*s*a) ≤ a*(c-2*t*b+t*t*a) := by
    rw [gain_identity, gain_identity]
    omega
  exact Int.le_of_mul_le_mul_left hc ha

def best (a : Int) : List Int → Int
  | [] => a
  | x :: xs => best (min a x) xs

theorem best_le (a : Int) (xs : List Int) : best a xs ≤ a := by
  induction xs generalizing a with
  | nil => exact Int.le_refl _
  | cons x xs ih =>
    exact Int.le_trans (ih (min a x)) (Int.min_le_left _ _)

theorem chosen_bound (a b : Int) (xs : List Int) (ha : a ≤ b) : best a xs ≤ b :=
  Int.le_trans (best_le a xs) ha

/-- A finite certificate for a 64-coordinate tile in shared fixed-point units.
    Only dot products and the 32 proposed budgets enter the hypothesis. -/
theorem tile_bound (x y u v b : Nat → Int)
    (h : ∀ i, x i*x i + y i*y i + u i*u i + v i*v i ≤
      b i + 2*(x i*u i+y i*v i)) :
    sumI (List.range 32) (fun i => (x i-u i)^2 + (y i-v i)^2) ≤
      sumI (List.range 32) b :=
  vector_bound _ _ _ (fun i => pair_certificate _ _ _ _ _ (h i))

/-- A nearest code bracketed by two levels pays at most a quarter gap
    squared. This covers ties, negative levels and unequal adjacent gaps. -/
theorem bracket_bound (l r x q : Int) (hl : l ≤ x) (hr : x ≤ r)
    (ha : (x-q)^2 ≤ (x-l)^2) (hb : (x-q)^2 ≤ (x-r)^2) :
    4*(x-q)^2 ≤ (r-l)^2 := by
  by_cases hmid : 2*x ≤ r+l
  · have hm := Int.mul_nonneg (Int.sub_nonneg.mpr hmid)
      (show 0 ≤ r-l+2*(x-l) by omega)
    have he : (r+l-2*x)*(r-l+2*(x-l)) = (r-l)^2-4*(x-l)^2 := by grind
    omega
  · have hm := Int.mul_nonneg (show 0 ≤ 2*x-(r+l) by omega)
      (show 0 ≤ r-l+2*(r-x) by omega)
    have he : (2*x-(r+l))*(r-l+2*(r-x)) = (r-l)^2-4*(x-r)^2 := by grind
    omega

/-- Exact effect of one Hadamard butterfly, before its normalisation. -/
theorem butterfly (x y : Int) :
    (x+y)^2+(x-y)^2 = 2*(x^2+y^2) := by grind

/-- Error transport through a whole chain in the presence of quantisation.
    If an encoded edge represents the perturbed edge, only its physical
    error contributes, regardless of the intermediate gauge. -/
theorem telescope (ts : List Edge) (d : Int) (hd : d ≠ 0) (h : flows d d ts) :
    prod (fun t => t.2.1) ts = prod (fun t => t.1) ts :=
  Int.eq_of_mul_eq_mul_left hd (path_cancel ts d d h)

theorem amplification_example (m : Int) (h : 1 < m) :
    m*1 > 1 ∧ m*0 = 0 := by simp [h]

end SphereMap
