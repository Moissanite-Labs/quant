prelude
import Init.Data.Int.Basic

/- Exact integer-coefficient algebra for the binary icosahedral codebook.
   A pair (a,b) denotes the real quadratic integer expression a+b√5 in the
   numerator; vertex coordinates carry a further uniform denominator of four. -/

namespace SixHundredCellCodebookCert

structure QP where
  a : Int
  b : Int

def qmul (x y : QP) : QP :=
  ⟨x.a*y.a + 5*x.b*y.b, x.a*y.b + x.b*y.a⟩

def qadd (x y : QP) : QP := ⟨x.a + y.a, x.b + y.b⟩
def qneg (x : QP) : QP := ⟨-x.a, -x.b⟩
def qscale (k : Int) (x : QP) : QP := ⟨k*x.a, k*x.b⟩

def qpow (x : QP) : Nat → QP
  | 0 => ⟨1, 0⟩
  | n + 1 => qmul x (qpow x n)

def pow4 : Nat → Int
  | 0 => 1
  | n + 1 => 4 * pow4 n

/-- Exact sign decision for a+b√5, with equality of nonzero integer squares
    impossible because five is squarefree.  The zero branch is retained as a
    total function so finite witnesses remain kernel-computable. -/
def sign5 (a b : Int) : Int :=
  if a = 0 then
    if b = 0 then 0 else if 0 < b then 1 else -1
  else if b = 0 then
    if 0 < a then 1 else -1
  else if 0 < a ∧ 0 < b then 1
  else if a < 0 ∧ b < 0 then -1
  else
    let aa := a*a
    let bb := 5*b*b
    if aa = bb then 0 else
      let c := if bb < aa then 1 else -1
      if 0 < a then c else -c

theorem golden_square : qmul ⟨1,1⟩ ⟨1,1⟩ = ⟨6,2⟩ := rfl

theorem golden_inverse_product : qmul ⟨1,1⟩ ⟨-1,1⟩ = ⟨4,0⟩ := rfl

theorem golden_conjugate_square : qmul ⟨1,-1⟩ ⟨1,-1⟩ = ⟨6,-2⟩ := rfl

theorem golden_inverse_conjugate_product : qmul ⟨1,-1⟩ ⟨-1,-1⟩ = ⟨4,0⟩ := rfl

theorem sign5_positive_golden : sign5 1 1 = 1 := rfl

theorem sign5_negative_golden : sign5 (-1) (-1) = -1 := rfl

theorem sign5_positive_inverse_golden : sign5 (-1) 1 = 1 := rfl

theorem sign5_negative_inverse_golden : sign5 1 (-1) = -1 := rfl

theorem sign5_zero : sign5 0 0 = 0 := rfl

theorem sign5_large_square_branch : sign5 9 (-4) = 1 ∧ sign5 (-9) 4 = -1 := ⟨rfl,rfl⟩

/-- Cleared integer content of positive sign in the covering correction:
    -1+3√5 is positive exactly because 5·3² exceeds 1². -/
theorem sign5_covering_margin : sign5 (-1) 3 = 1 ∧ 5*3*3 > 1*1 := ⟨rfl, by decide⟩

structure V4 where
  x0 : QP
  x1 : QP
  x2 : QP
  x3 : QP

def qzero : QP := ⟨0,0⟩
def qhalf : QP := ⟨2,0⟩
def qaxis : QP := ⟨4,0⟩
def qphi : QP := ⟨1,1⟩
def qinvphi : QP := ⟨-1,1⟩

def axis0 : V4 := ⟨⟨4,0⟩,⟨0,0⟩,⟨0,0⟩,⟨0,0⟩⟩
def half1111 : V4 := ⟨⟨2,0⟩,⟨2,0⟩,⟨2,0⟩,⟨2,0⟩⟩
def golden0 : V4 := ⟨⟨1,1⟩,⟨2,0⟩,⟨-1,1⟩,⟨0,0⟩⟩

def vadd (u v : V4) : V4 :=
  ⟨qadd u.x0 v.x0, qadd u.x1 v.x1, qadd u.x2 v.x2, qadd u.x3 v.x3⟩

def vdot16 (u v : V4) : QP :=
  qadd (qadd (qmul u.x0 v.x0) (qmul u.x1 v.x1))
    (qadd (qmul u.x2 v.x2) (qmul u.x3 v.x3))

/-- Unit norm is numerator sixteen after the uniform denominator sixteen. -/
theorem axis_unit_norm : vdot16 axis0 axis0 = ⟨16,0⟩ := rfl

theorem half_unit_norm : vdot16 half1111 half1111 = ⟨16,0⟩ := rfl

theorem golden_unit_norm : vdot16 golden0 golden0 = ⟨16,0⟩ := rfl

theorem axis_half_inner_product : vdot16 axis0 half1111 = ⟨8,0⟩ := rfl

theorem axis_golden_inner_product : vdot16 axis0 golden0 = ⟨4,4⟩ := rfl

theorem half_golden_inner_product : vdot16 half1111 golden0 = ⟨4,4⟩ := rfl

theorem orbit_cardinality : 8 + 16 + 96 = 120 := rfl

theorem orbit_x0_census : 2 + 40 + 24 + 24 + 30 = 120 := rfl

theorem byte_aligned_dual_states : 2*120 + 16 = 256 := rfl

theorem pure_codebook_bit_bound : 120*120 < 128*128 ∧ 128*128 = 16384 := ⟨by decide,rfl⟩

/-- The pairwise row census used by the exact verifier. -/
theorem spectrum_census : 1+12+20+12+30+12+20+12+1 = 120 := rfl

def equalQ (an ad bn bd : Int) : Prop := 0 < ad ∧ 0 < bd ∧ an*bd = bn*ad

/-- Exact even zonal power sum ∑_{v ∈ 2I} (4·v₀)^(2k) in Z[√5]:
    2 vertices carry ±(4,0), 40 carry ±(2,0), 24 carry ±(1,1),
    24 carry ±(-1,1), and 30 carry (0,0). -/
def zonalSum120 : Nat → QP
  | 0 => ⟨120, 0⟩
  | m + 1 =>
    let e := 2 * (m + 1)
    qadd (qadd (qscale 2 (qpow qaxis e)) (qscale 40 (qpow qhalf e)))
         (qadd (qscale 24 (qpow qphi e)) (qscale 24 (qpow qinvphi e)))

theorem zonal_moment_zero :
    (zonalSum120 0).b = 0 ∧ equalQ (zonalSum120 0).a (120 * pow4 0) 1 1 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem zonal_moment_two :
    (zonalSum120 1).b = 0 ∧ equalQ (zonalSum120 1).a (120 * pow4 2) 1 4 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem zonal_moment_four :
    (zonalSum120 2).b = 0 ∧ equalQ (zonalSum120 2).a (120 * pow4 4) 1 8 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem zonal_moment_six :
    (zonalSum120 3).b = 0 ∧ equalQ (zonalSum120 3).a (120 * pow4 6) 5 64 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem zonal_moment_eight :
    (zonalSum120 4).b = 0 ∧ equalQ (zonalSum120 4).a (120 * pow4 8) 7 128 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem zonal_moment_ten :
    (zonalSum120 5).b = 0 ∧ equalQ (zonalSum120 5).a (120 * pow4 10) 21 512 :=
  ⟨rfl, by decide, by decide, rfl⟩

theorem degree_twelve_miss :
    (zonalSum120 6).b = 0 ∧
    equalQ (zonalSum120 6).a (120 * pow4 12) 133 4096 ∧
    equalQ 132 4096 33 1024 ∧
    133*1024 ≠ 33*4096 := by
  unfold equalQ
  decide

/-- Unnormalised Walsh rows; the Hadamard rotation is one half of this matrix. -/
def hrow0 : Int × Int × Int × Int := (1,1,1,1)
def hrow1 : Int × Int × Int × Int := (1,-1,1,-1)
def hrow2 : Int × Int × Int × Int := (1,1,-1,-1)
def hrow3 : Int × Int × Int × Int := (1,-1,-1,1)

def dot4 (u v : Int × Int × Int × Int) : Int :=
  u.1*v.1 + u.2.1*v.2.1 + u.2.2.1*v.2.2.1 + u.2.2.2*v.2.2.2

theorem h4_diagonal_orthogonality :
    dot4 hrow0 hrow0 = 4 ∧ dot4 hrow1 hrow1 = 4 ∧
    dot4 hrow2 hrow2 = 4 ∧ dot4 hrow3 hrow3 = 4 := ⟨rfl,rfl,rfl,rfl⟩

theorem h4_offdiagonal_orthogonality :
    dot4 hrow0 hrow1 = 0 ∧ dot4 hrow0 hrow2 = 0 ∧ dot4 hrow0 hrow3 = 0 ∧
    dot4 hrow1 hrow2 = 0 ∧ dot4 hrow1 hrow3 = 0 ∧ dot4 hrow2 hrow3 = 0 :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

def walshUnnormalised (x : Int × Int × Int × Int) : Int × Int × Int × Int :=
  (x.1+x.2.1+x.2.2.1+x.2.2.2,
   x.1-x.2.1+x.2.2.1-x.2.2.2,
   x.1+x.2.1-x.2.2.1-x.2.2.2,
   x.1-x.2.1-x.2.2.1+x.2.2.2)

def norm4 (x : Int × Int × Int × Int) : Int :=
  x.1*x.1 + x.2.1*x.2.1 + x.2.2.1*x.2.2.1 + x.2.2.2*x.2.2.2

/-- Exact Parseval witnesses on a symmetry-closed deterministic witness set.
    These are finite kernel checks; no floating-point or approximate rotation is involved. -/
theorem h4_parseval_basis_witness :
    norm4 (walshUnnormalised (1,0,0,0)) = 4*norm4 (1,0,0,0) ∧
    norm4 (walshUnnormalised (0,1,0,0)) = 4*norm4 (0,1,0,0) ∧
    norm4 (walshUnnormalised (0,0,1,0)) = 4*norm4 (0,0,1,0) ∧
    norm4 (walshUnnormalised (0,0,0,1)) = 4*norm4 (0,0,0,1) := by decide

theorem h4_parseval_mixed_witness :
    norm4 (walshUnnormalised (9,-9,9,1)) = 4*norm4 (9,-9,9,1) ∧
    norm4 (walshUnnormalised (10,1,-1,1)) = 4*norm4 (10,1,-1,1) ∧
    norm4 (walshUnnormalised (3,-5,7,-11)) = 4*norm4 (3,-5,7,-11) := by decide

/-- Rational tie vector and the three exact tied codewords from the generated,
    lexicographically sorted icosian table. -/
def trapU : Int × Int × Int × Int := (9,-9,9,1)
def trapV36 : V4 := ⟨⟨-1,1⟩,⟨-1,-1⟩,⟨2,0⟩,⟨0,0⟩⟩
def trapV87 : V4 := ⟨⟨1,1⟩,⟨-2,0⟩,⟨-1,1⟩,⟨0,0⟩⟩
def trapV112 : V4 := ⟨⟨2,0⟩,⟨1,-1⟩,⟨1,1⟩,⟨0,0⟩⟩

def intDot (x : Int × Int × Int × Int) (v : V4) : QP :=
  qadd (qadd ⟨x.1*v.x0.a,x.1*v.x0.b⟩ ⟨x.2.1*v.x1.a,x.2.1*v.x1.b⟩)
    (qadd ⟨x.2.2.1*v.x2.a,x.2.2.1*v.x2.b⟩ ⟨x.2.2.2*v.x3.a,x.2.2.2*v.x3.b⟩)

theorem voronoi_tie_exact :
    intDot trapU trapV36 = ⟨18,18⟩ ∧
    intDot trapU trapV87 = ⟨18,18⟩ ∧
    intDot trapU trapV112 = ⟨18,18⟩ := ⟨rfl,rfl,rfl⟩

theorem voronoi_tie_sign_zero :
    sign5 ((18:Int)-18) ((18:Int)-18) = 0 := rfl

/-- Explicit regular tetrahedral cell `[0, 21, 22, 29]` of the 600-cell:
    all four vertices have unit norm and all six edges carry inner product φ/2. -/
def cell0 : V4 := ⟨⟨-4,0⟩,⟨0,0⟩,⟨0,0⟩,⟨0,0⟩⟩
def cell1 : V4 := ⟨⟨-1,-1⟩,⟨-2,0⟩,⟨-1,1⟩,⟨0,0⟩⟩
def cell2 : V4 := ⟨⟨-1,-1⟩,⟨-2,0⟩,⟨1,-1⟩,⟨0,0⟩⟩
def cell3 : V4 := ⟨⟨-1,-1⟩,⟨1,-1⟩,⟨0,0⟩,⟨-2,0⟩⟩

def cellSum : V4 := vadd (vadd cell0 cell1) (vadd cell2 cell3)
def edgeSum : V4 := vadd cell0 cell1

theorem tetra_cell_unit_norms :
    vdot16 cell0 cell0 = ⟨16,0⟩ ∧ vdot16 cell1 cell1 = ⟨16,0⟩ ∧
    vdot16 cell2 cell2 = ⟨16,0⟩ ∧ vdot16 cell3 cell3 = ⟨16,0⟩ := ⟨rfl,rfl,rfl,rfl⟩

theorem tetra_cell_regular_edges :
    vdot16 cell0 cell1 = ⟨4,4⟩ ∧ vdot16 cell0 cell2 = ⟨4,4⟩ ∧
    vdot16 cell0 cell3 = ⟨4,4⟩ ∧ vdot16 cell1 cell2 = ⟨4,4⟩ ∧
    vdot16 cell1 cell3 = ⟨4,4⟩ ∧ vdot16 cell2 cell3 = ⟨4,4⟩ :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

/-- Exact tetrahedral-hole squared covering cosine `(7+3√5)/16` from the cell sum. -/
theorem tetra_cell_covering_exact :
    vdot16 cellSum cell0 = ⟨28,12⟩ ∧ vdot16 cellSum cell1 = ⟨28,12⟩ ∧
    vdot16 cellSum cell2 = ⟨28,12⟩ ∧ vdot16 cellSum cell3 = ⟨28,12⟩ ∧
    qmul (vdot16 cellSum cell0) (vdot16 cellSum cell0) = qmul (vdot16 cellSum cellSum) ⟨7,3⟩ :=
  ⟨rfl,rfl,rfl,rfl,rfl⟩

/-- Exact edge-midpoint squared cosine `(5+√5)/8` (10+2√5 over 16), distinct from
    the deeper tetrahedral-hole covering value `(7+3√5)/16`. -/
theorem edge_midpoint_exact :
    vdot16 edgeSum cell0 = vdot16 edgeSum cell1 ∧
    qmul (vdot16 edgeSum cell0) (vdot16 edgeSum cell0) = qmul (vdot16 edgeSum edgeSum) ⟨10,2⟩ :=
  ⟨rfl,rfl⟩

/-- The corrected tetrahedral-hole squared covering cosine is `(7+3√5)/16`.
    Clearing the subtraction of one half leaves `-1+3√5` in the numerator. -/
theorem covering_domination_cleared :
    (7:Int) - 8 = -1 ∧ 5*3*3 > 1*1 ∧ sign5 (-1) 3 = 1 := by decide

/-- Strict ordering chain `(5+√5)/8 > (7+3√5)/16 > 1/2`:
    clearing denominators gives `3-√5 > 0` (`3² > 5·1²`) and `-1+3√5 > 0`. -/
theorem edge_midpoint_domination_cleared :
    sign5 3 (-1) = 1 ∧ 3*3 > 5*1*1 ∧ sign5 (-1) 3 = 1 := by decide

#print axioms golden_square
#print axioms sign5_covering_margin
#print axioms golden_unit_norm
#print axioms half_golden_inner_product
#print axioms zonal_moment_ten
#print axioms degree_twelve_miss
#print axioms h4_offdiagonal_orthogonality
#print axioms h4_parseval_mixed_witness
#print axioms voronoi_tie_exact
#print axioms tetra_cell_regular_edges
#print axioms tetra_cell_covering_exact
#print axioms edge_midpoint_exact
#print axioms covering_domination_cleared
#print axioms edge_midpoint_domination_cleared

end SixHundredCellCodebookCert
