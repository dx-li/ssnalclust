import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import SsnalClustFormal.Moreau

/-!
# Weighted Convex Clustering: Graph Adjoint, Fenchel Duality, KKT, and Safe Screening

This module formalizes the primal-dual certification theory of `ssnalclust.solvers`:

* Graph incidence operator `incidence` (`B`) and its exact adjoint `incidenceAdj` (`Bᵀ`),
  with the **Graph Adjoint Identity** `∑ e, ⟪B U e, Z e⟫ = ∑ i, ⟪U i, Bᵀ Z i⟫`
  (directly verifying the fix to Bug 2.1 in `solvers.py`).
* Primal objective `primalObj` and Fenchel dual objective `dualObj`.
* **Exact Fenchel-Slack Identity** decomposing `P(U) - D(Z)` into a sum of squares of
  stationarity residuals plus edge Fenchel slacks (avoiding floating-point cancellation).
* **Weak Duality** `D(Z) ≤ P(U)` for dual-feasible `Z`.
* **KKT Zero-Gap Characterization** `P(U) = D(Z) ↔ stationarity ∧ edge complementarity`.
* **Strong-Convexity Centroid Error Bound** (`center_error_bound`):
  `∑ i, ‖U i - U* i‖² ≤ (2 / μ) * (P(U) - D(Z))`.
* **Safe Edge Separation / Screening Theorem**: if `‖B U e‖ > √2 * R` with
  `R = √(2 * (P(U) - D(Z)) / μ)`, then `B U* e ≠ 0`.
-/

open scoped BigOperators RealInnerProductSpace

namespace SsnalClustFormal

section GraphOperators

variable {n m : ℕ}

/-- Graph incidence operator `(B U) e = U (src e) - U (dst e)`. -/
def incidence {E : Type*} [Sub E] (src dst : Fin m → Fin n) (U : Fin n → E) : Fin m → E :=
  fun e => U (src e) - U (dst e)

/-- Adjoint (divergence) operator `(Bᵀ Z) i = ∑_{src e = i} Z e - ∑_{dst e = i} Z e`. -/
def incidenceAdj {E : Type*} [AddCommGroup E] (src dst : Fin m → Fin n) (Z : Fin m → E) :
    Fin n → E :=
  fun i =>
    (∑ e : Fin m, if src e = i then Z e else 0) -
    (∑ e : Fin m, if dst e = i then Z e else 0)

private lemma sum_inner_ite {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (f : Fin m → Fin n) (U : Fin n → E) (Z : Fin m → E) :
    ∑ i : Fin n, ⟪U i, ∑ e : Fin m, if f e = i then Z e else 0⟫ =
      ∑ e : Fin m, ⟪U (f e), Z e⟫ := by
  calc
    ∑ i : Fin n, ⟪U i, ∑ e : Fin m, if f e = i then Z e else 0⟫
        = ∑ i : Fin n, ∑ e : Fin m, ⟪U i, if f e = i then Z e else 0⟫ := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [inner_sum]
    _ = ∑ i : Fin n, ∑ e : Fin m, if f e = i then ⟪U i, Z e⟫ else 0 := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun e _ => ?_
          split_ifs <;> simp
    _ = ∑ e : Fin m, ∑ i : Fin n, if f e = i then ⟪U i, Z e⟫ else 0 := Finset.sum_comm
    _ = ∑ e : Fin m, ⟪U (f e), Z e⟫ := by
          refine Finset.sum_congr rfl fun e _ => ?_
          simp

/-- **Graph Adjoint Identity**: `∑ e, ⟪(B U) e, Z e⟫ = ∑ i, ⟪U i, (Bᵀ Z) i⟫`. -/
theorem graph_adjoint_identity {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (src dst : Fin m → Fin n) (U : Fin n → E) (Z : Fin m → E) :
    ∑ e : Fin m, ⟪incidence src dst U e, Z e⟫ =
      ∑ i : Fin n, ⟪U i, incidenceAdj src dst Z i⟫ := by
  unfold incidence incidenceAdj
  calc
    ∑ e : Fin m, ⟪U (src e) - U (dst e), Z e⟫
        = (∑ e : Fin m, ⟪U (src e), Z e⟫) - (∑ e : Fin m, ⟪U (dst e), Z e⟫) := by
          simp_rw [inner_sub_left, Finset.sum_sub_distrib]
    _ = (∑ i : Fin n, ⟪U i, ∑ e : Fin m, if src e = i then Z e else 0⟫) -
        (∑ i : Fin n, ⟪U i, ∑ e : Fin m, if dst e = i then Z e else 0⟫) := by
          rw [sum_inner_ite src U Z, sum_inner_ite dst U Z]
    _ = ∑ i : Fin n, ⟪U i, (∑ e : Fin m, if src e = i then Z e else 0) -
          (∑ e : Fin m, if dst e = i then Z e else 0)⟫ := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [inner_sub_right]

end GraphOperators

section FenchelDuality

variable {n m : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Weighted convex clustering primal objective:
`P(U) = (1/2) ∑_i m_i ‖U_i - X_i‖² + ∑_e r_e ‖(B U)_e‖`. -/
noncomputable def primalObj (src dst : Fin m → Fin n) (mass : Fin n → ℝ) (rad : Fin m → ℝ)
    (X U : Fin n → E) : ℝ :=
  (1 / 2 : ℝ) * (∑ i : Fin n, mass i * ‖U i - X i‖ ^ 2) +
  ∑ e : Fin m, rad e * ‖incidence src dst U e‖

/-- Fenchel dual objective:
`D(Z) = ∑_e ⟪(B X)_e, Z_e⟫ - (1/2) ∑_i ‖(Bᵀ Z)_i‖² / m_i`. -/
noncomputable def dualObj (src dst : Fin m → Fin n) (mass : Fin n → ℝ)
    (X : Fin n → E) (Z : Fin m → E) : ℝ :=
  (∑ e : Fin m, ⟪incidence src dst X e, Z e⟫) -
  (1 / 2 : ℝ) * ∑ i : Fin n, ‖incidenceAdj src dst Z i‖ ^ 2 / mass i

/-- **Exact Fenchel-Slack Identity**:
`P(U) - D(Z) = (1/2) ∑_i (1 / m_i) ‖m_i (U_i - X_i) + (Bᵀ Z)_i‖² + ∑_e (r_e ‖(B U)_e‖ - ⟪Z_e, (B U)_e⟫)`. -/
theorem fenchel_slack_identity (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) (rad : Fin m → ℝ)
    (X U : Fin n → E) (Z : Fin m → E) :
    primalObj src dst mass rad X U - dualObj src dst mass X Z =
      (1 / 2 : ℝ) * (∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2) +
      ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) := by
  have hnode : ∀ i : Fin n,
      (1 / 2 : ℝ) * ((1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2) =
        (1 / 2 : ℝ) * (mass i * ‖U i - X i‖ ^ 2) +
        (1 / 2 : ℝ) * (‖incidenceAdj src dst Z i‖ ^ 2 / mass i) +
        ⟪U i, incidenceAdj src dst Z i⟫ - ⟪X i, incidenceAdj src dst Z i⟫ := by
    intro i
    have hm : mass i ≠ 0 := (hmass i).ne'
    have hsq : ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 =
        mass i ^ 2 * ‖U i - X i‖ ^ 2 +
        2 * mass i * (⟪U i, incidenceAdj src dst Z i⟫ - ⟪X i, incidenceAdj src dst Z i⟫) +
        ‖incidenceAdj src dst Z i‖ ^ 2 := by
      rw [norm_add_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
        inner_smul_left, inner_sub_left]
      simp only [conj_trivial]
      ring
    rw [hsq]
    field_simp [hm]
    ring
  have hsum_node :
      (1 / 2 : ℝ) * (∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2) =
        (1 / 2 : ℝ) * (∑ i : Fin n, mass i * ‖U i - X i‖ ^ 2) +
        (1 / 2 : ℝ) * (∑ i : Fin n, ‖incidenceAdj src dst Z i‖ ^ 2 / mass i) +
        (∑ i : Fin n, ⟪U i, incidenceAdj src dst Z i⟫) -
        (∑ i : Fin n, ⟪X i, incidenceAdj src dst Z i⟫) := by
    rw [Finset.mul_sum]
    calc
      ∑ i : Fin n, (1 / 2 : ℝ) * ((1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2)
          = ∑ i : Fin n, ((1 / 2 : ℝ) * (mass i * ‖U i - X i‖ ^ 2) +
              (1 / 2 : ℝ) * (‖incidenceAdj src dst Z i‖ ^ 2 / mass i) +
              ⟪U i, incidenceAdj src dst Z i⟫ - ⟪X i, incidenceAdj src dst Z i⟫) :=
            Finset.sum_congr rfl fun i _ => hnode i
      _ = (∑ i : Fin n, (1 / 2 : ℝ) * (mass i * ‖U i - X i‖ ^ 2)) +
          (∑ i : Fin n, (1 / 2 : ℝ) * (‖incidenceAdj src dst Z i‖ ^ 2 / mass i)) +
          (∑ i : Fin n, ⟪U i, incidenceAdj src dst Z i⟫) -
          (∑ i : Fin n, ⟪X i, incidenceAdj src dst Z i⟫) := by
            simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
      _ = _ := by
            rw [← Finset.mul_sum, ← Finset.mul_sum]
  have hsum_edge :
      ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) =
        (∑ e : Fin m, rad e * ‖incidence src dst U e‖) -
        ∑ i : Fin n, ⟪U i, incidenceAdj src dst Z i⟫ := by
    rw [Finset.sum_sub_distrib, ← graph_adjoint_identity src dst U Z]
    congr 1
    refine Finset.sum_congr rfl fun e _ => real_inner_comm _ _
  have hX : ∑ i : Fin n, ⟪X i, incidenceAdj src dst Z i⟫ =
      ∑ e : Fin m, ⟪incidence src dst X e, Z e⟫ :=
    (graph_adjoint_identity src dst X Z).symm
  unfold primalObj dualObj
  rw [hsum_node, hsum_edge, hX]
  ring

/-- Each edge Fenchel slack `r_e ‖(B U)_e‖ - ⟪Z_e, (B U)_e⟫` is nonnegative when `‖Z_e‖ ≤ r_e`. -/
lemma edge_slack_nonneg {r : ℝ} {z d : E} (hz : ‖z‖ ≤ r) :
    0 ≤ r * ‖d‖ - ⟪z, d⟫ := by
  have hcs : ⟪z, d⟫ ≤ r * ‖d‖ :=
    (real_inner_le_norm z d).trans (mul_le_mul_of_nonneg_right hz (norm_nonneg d))
  linarith

/-- **Weak Duality**: for any dual-feasible `Z` (`∀ e, ‖Z e‖ ≤ rad e`), `D(Z) ≤ P(U)`. -/
theorem weak_duality (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) {rad : Fin m → ℝ}
    (X U : Fin n → E) {Z : Fin m → E} (hZ : ∀ e, ‖Z e‖ ≤ rad e) :
    dualObj src dst mass X Z ≤ primalObj src dst mass rad X U := by
  have hid := fenchel_slack_identity src dst hmass rad X U Z
  have h1 : 0 ≤ ∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 := by
    refine Finset.sum_nonneg fun i _ => ?_
    have hm : 0 < mass i := hmass i
    positivity
  have h2 : 0 ≤ ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) :=
    Finset.sum_nonneg fun e _ => edge_slack_nonneg (hZ e)
  linarith

/-- **KKT Zero-Gap Characterization**: for dual-feasible `Z`, `P(U) = D(Z)` if and only if
stationarity holds at every node and edge complementarity holds at every edge. -/
theorem kkt_zero_gap_iff (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) {rad : Fin m → ℝ}
    (X U : Fin n → E) {Z : Fin m → E} (hZ : ∀ e, ‖Z e‖ ≤ rad e) :
    primalObj src dst mass rad X U = dualObj src dst mass X Z ↔
      (∀ i : Fin n, mass i • (U i - X i) + incidenceAdj src dst Z i = 0) ∧
      (∀ e : Fin m, ⟪Z e, incidence src dst U e⟫ = rad e * ‖incidence src dst U e‖) := by
  have hid := fenchel_slack_identity src dst hmass rad X U Z
  have hnode_nonneg : ∀ i ∈ (Finset.univ : Finset (Fin n)),
      0 ≤ (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 := by
    intro i _
    have hm : 0 < mass i := hmass i
    positivity
  have hedge_nonneg : ∀ e ∈ (Finset.univ : Finset (Fin m)),
      0 ≤ rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫ := by
    intro e _
    exact edge_slack_nonneg (hZ e)
  constructor
  · intro heq
    have hsum1_nn : 0 ≤ ∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 :=
      Finset.sum_nonneg hnode_nonneg
    have hsum2_nn : 0 ≤ ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) :=
      Finset.sum_nonneg hedge_nonneg
    have hsum1_zero : ∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 = 0 := by
      linarith
    have hsum2_zero : ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) = 0 := by
      linarith
    constructor
    · intro i
      have hi := (Finset.sum_eq_zero_iff_of_nonneg hnode_nonneg).mp hsum1_zero i (Finset.mem_univ i)
      have hpos : (1 / mass i) ≠ 0 := one_div_ne_zero (hmass i).ne'
      have hsq0 : ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 = 0 :=
        (mul_eq_zero.mp hi).resolve_left hpos
      exact norm_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    · intro e
      have he := (Finset.sum_eq_zero_iff_of_nonneg hedge_nonneg).mp hsum2_zero e (Finset.mem_univ e)
      linarith
  · rintro ⟨hstat, hcomp⟩
    have hsum1 : ∑ i : Fin n, (1 / mass i) * ‖mass i • (U i - X i) + incidenceAdj src dst Z i‖ ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      rw [hstat i, norm_zero, zero_pow two_ne_zero, mul_zero]
    have hsum2 : ∑ e : Fin m, (rad e * ‖incidence src dst U e‖ - ⟪Z e, incidence src dst U e⟫) = 0 := by
      refine Finset.sum_eq_zero fun e _ => ?_
      rw [hcomp e, sub_self]
    linarith

/-- Proximal KKT characterization: under `∀ e, 0 ≤ rad e`, `P(U) = D(Z)` with dual-feasible `Z`
is equivalent to node stationarity together with the cancellation-free proximal edge condition
`Z e = projL2Ball (rad e) (B U e + Z e)`. -/
theorem kkt_zero_gap_prox_iff (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U : Fin n → E) (Z : Fin m → E) :
    ((∀ e, ‖Z e‖ ≤ rad e) ∧ primalObj src dst mass rad X U = dualObj src dst mass X Z) ↔
      (∀ i : Fin n, mass i • (U i - X i) + incidenceAdj src dst Z i = 0) ∧
      (∀ e : Fin m, Z e = projL2Ball (rad e) (incidence src dst U e + Z e)) := by
  constructor
  · rintro ⟨hZ, hgap⟩
    have ⟨hstat, hcomp⟩ := (kkt_zero_gap_iff src dst hmass X U hZ).mp hgap
    refine ⟨hstat, fun e => (kkt_edge_iff_subgrad (hrad e) _ _).mpr ⟨hZ e, hcomp e⟩⟩
  · rintro ⟨hstat, hprox⟩
    have hZ : ∀ e, ‖Z e‖ ≤ rad e := fun e => ((kkt_edge_iff_subgrad (hrad e) _ _).mp (hprox e)).1
    have hcomp : ∀ e, ⟪Z e, incidence src dst U e⟫ = rad e * ‖incidence src dst U e‖ :=
      fun e => ((kkt_edge_iff_subgrad (hrad e) _ _).mp (hprox e)).2
    exact ⟨hZ, (kkt_zero_gap_iff src dst hmass X U hZ).mpr ⟨hstat, hcomp⟩⟩

end FenchelDuality

section StrongConvexityAndScreening

variable {n m : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Convex-combination identity for squared Euclidean distance. -/
private lemma sq_norm_convex_comb (x u u_star : E) (t : ℝ) :
    ‖((1 - t) • u_star + t • u) - x‖ ^ 2 =
      (1 - t) * ‖u_star - x‖ ^ 2 + t * ‖u - x‖ ^ 2 - t * (1 - t) * ‖u - u_star‖ ^ 2 := by
  have h1 : ((1 - t) • u_star + t • u) - x = (1 - t) • (u_star - x) + t • (u - x) := by
    rw [smul_sub, smul_sub]
    have hx : (1 - t) • x + t • x = x := by rw [← add_smul]; norm_num
    calc
      (1 - t) • u_star + t • u - x = (1 - t) • u_star + t • u - ((1 - t) • x + t • x) := by
        rw [hx]
      _ = (1 - t) • u_star - (1 - t) • x + (t • u - t • x) := by abel
  have h2 : u - u_star = (u - x) - (u_star - x) := by abel
  rw [h1, norm_add_sq_real, h2, norm_sub_sq_real (u - x) (u_star - x)]
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs,
    inner_smul_left, inner_smul_right, real_inner_comm (u_star - x) (u - x)]
  simp only [conj_trivial]
  ring

/-- Strong convexity of `primalObj` along any line segment: for `0 ≤ t ≤ 1` and `∀ e, 0 ≤ rad e`,
`P((1 - t) U* + t U) ≤ (1 - t) P(U*) + t P(U) - (1/2) t (1 - t) ∑_i m_i ‖U_i - U*_i‖²`. -/
theorem primalObj_strong_convex (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 ≤ mass i) {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U_star U : Fin n → E) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    primalObj src dst mass rad X (fun i => (1 - t) • U_star i + t • U i) ≤
      (1 - t) * primalObj src dst mass rad X U_star +
      t * primalObj src dst mass rad X U -
      (1 / 2 : ℝ) * t * (1 - t) * ∑ i : Fin n, mass i * ‖U i - U_star i‖ ^ 2 := by
  have hquad :
      ∑ i : Fin n, mass i * ‖((1 - t) • U_star i + t • U i) - X i‖ ^ 2 =
        (1 - t) * (∑ i : Fin n, mass i * ‖U_star i - X i‖ ^ 2) +
        t * (∑ i : Fin n, mass i * ‖U i - X i‖ ^ 2) -
        t * (1 - t) * ∑ i : Fin n, mass i * ‖U i - U_star i‖ ^ 2 := by
    calc
      ∑ i : Fin n, mass i * ‖((1 - t) • U_star i + t • U i) - X i‖ ^ 2
          = ∑ i : Fin n, ((1 - t) * (mass i * ‖U_star i - X i‖ ^ 2) +
              t * (mass i * ‖U i - X i‖ ^ 2) -
              t * (1 - t) * (mass i * ‖U i - U_star i‖ ^ 2)) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [sq_norm_convex_comb]
            ring
      _ = (∑ i : Fin n, (1 - t) * (mass i * ‖U_star i - X i‖ ^ 2)) +
          (∑ i : Fin n, t * (mass i * ‖U i - X i‖ ^ 2)) -
          (∑ i : Fin n, t * (1 - t) * (mass i * ‖U i - U_star i‖ ^ 2)) := by
            simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
      _ = _ := by
            rw [← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
  have hedge :
      ∑ e : Fin m, rad e * ‖incidence src dst (fun i => (1 - t) • U_star i + t • U i) e‖ ≤
        (1 - t) * (∑ e : Fin m, rad e * ‖incidence src dst U_star e‖) +
        t * (∑ e : Fin m, rad e * ‖incidence src dst U e‖) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun e _ => ?_
    have hlin : incidence src dst (fun i => (1 - t) • U_star i + t • U i) e =
        (1 - t) • incidence src dst U_star e + t • incidence src dst U e := by
      unfold incidence
      rw [smul_sub, smul_sub, add_sub_add_comm]
    have htri : ‖(1 - t) • incidence src dst U_star e + t • incidence src dst U e‖ ≤
        (1 - t) * ‖incidence src dst U_star e‖ + t * ‖incidence src dst U e‖ := by
      calc
        ‖(1 - t) • incidence src dst U_star e + t • incidence src dst U e‖
            ≤ ‖(1 - t) • incidence src dst U_star e‖ + ‖t • incidence src dst U e‖ :=
              norm_add_le _ _
        _ = (1 - t) * ‖incidence src dst U_star e‖ + t * ‖incidence src dst U e‖ := by
              rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
                abs_of_nonneg (by linarith), abs_of_nonneg ht0]
    have hmul := mul_le_mul_of_nonneg_left htri (hrad e)
    rw [hlin]
    linarith
  have _ := hmass
  unfold primalObj
  rw [hquad]
  linarith

/-- **Quadratic Growth at Any Primal Minimizer**:
if `U*` minimizes `P`, then `(1/2) ∑_i m_i ‖U_i - U*_i‖² ≤ P(U) - P(U*)`. -/
theorem primalObj_quadratic_growth (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 ≤ mass i) {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U_star U : Fin n → E)
    (hmin : ∀ V : Fin n → E, primalObj src dst mass rad X U_star ≤ primalObj src dst mass rad X V) :
    (1 / 2 : ℝ) * (∑ i : Fin n, mass i * ‖U i - U_star i‖ ^ 2) ≤
      primalObj src dst mass rad X U - primalObj src dst mass rad X U_star := by
  set A := (1 / 2 : ℝ) * (∑ i : Fin n, mass i * ‖U i - U_star i‖ ^ 2)
  set B := primalObj src dst mass rad X U - primalObj src dst mass rad X U_star
  have hB0 : 0 ≤ B := sub_nonneg.mpr (hmin U)
  have hseg : ∀ t : ℝ, 0 < t → t ≤ 1 → (1 - t) * A ≤ B := by
    intro t ht0 ht1
    have hsc := primalObj_strong_convex src dst hmass hrad X U_star U ht0.le ht1
    have hopt := hmin (fun i => (1 - t) • U_star i + t • U i)
    have hcomb : t * ((1 - t) * A) ≤ t * B := by
      dsimp only [A, B]
      linarith
    exact le_of_mul_le_mul_left hcomb ht0
  by_contra hlt
  push Not at hlt
  have hApos : 0 < A := by linarith
  set t := (A - B) / (2 * A)
  have ht0 : 0 < t := by positivity
  have ht1 : t ≤ 1 := by
    rw [div_le_one (by positivity : 0 < 2 * A)]
    linarith
  have h1 := hseg t ht0 ht1
  have h2 : (1 - t) * A = (A + B) / 2 := by
    dsimp only [t]
    field_simp [hApos.ne']
    ring
  linarith

/-- **Strong-Convexity Centroid Error Bound (`center_error_bound`)**:
if `U*` minimizes `P`, `Z` is dual-feasible, and `0 < μ ≤ mass i` for all `i`, then
`(μ / 2) ∑_i ‖U_i - U*_i‖² ≤ P(U) - P(U*) ≤ P(U) - D(Z)`. -/
theorem center_error_bound_le_gap (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    {μ : ℝ} (hμ : 0 < μ) (hmass_ge : ∀ i, μ ≤ mass i)
    {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U_star U : Fin n → E)
    (hmin : ∀ V : Fin n → E, primalObj src dst mass rad X U_star ≤ primalObj src dst mass rad X V)
    {Z : Fin m → E} (hZ : ∀ e, ‖Z e‖ ≤ rad e) :
    (μ / 2) * (∑ i : Fin n, ‖U i - U_star i‖ ^ 2) ≤
      primalObj src dst mass rad X U - primalObj src dst mass rad X U_star ∧
    primalObj src dst mass rad X U - primalObj src dst mass rad X U_star ≤
      primalObj src dst mass rad X U - dualObj src dst mass X Z := by
  have hmass_pos : ∀ i, 0 < mass i := fun i => lt_of_lt_of_le hμ (hmass_ge i)
  have hmass_nn : ∀ i, 0 ≤ mass i := fun i => (hmass_pos i).le
  have hqg := primalObj_quadratic_growth src dst hmass_nn hrad X U_star U hmin
  have hμ_sum : μ * (∑ i : Fin n, ‖U i - U_star i‖ ^ 2) ≤
      ∑ i : Fin n, mass i * ‖U i - U_star i‖ ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    exact mul_le_mul_of_nonneg_right (hmass_ge i) (sq_nonneg _)
  have hwd := weak_duality src dst hmass_pos X U_star hZ
  constructor <;> linarith

/-- **Centroid Squared-Frobenius Error Bound**:
`∑_i ‖U_i - U*_i‖² ≤ (2 / μ) * (P(U) - D(Z))`. -/
theorem center_error_bound (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    {μ : ℝ} (hμ : 0 < μ) (hmass_ge : ∀ i, μ ≤ mass i)
    {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U_star U : Fin n → E)
    (hmin : ∀ V : Fin n → E, primalObj src dst mass rad X U_star ≤ primalObj src dst mass rad X V)
    {Z : Fin m → E} (hZ : ∀ e, ‖Z e‖ ≤ rad e) :
    ∑ i : Fin n, ‖U i - U_star i‖ ^ 2 ≤
      (2 / μ) * (primalObj src dst mass rad X U - dualObj src dst mass X Z) := by
  have ⟨h1, h2⟩ := center_error_bound_le_gap src dst hμ hmass_ge hrad X U_star U hmin hZ
  have hle : (μ / 2) * (∑ i : Fin n, ‖U i - U_star i‖ ^ 2) ≤
      primalObj src dst mass rad X U - dualObj src dst mass X Z := h1.trans h2
  have hmul := mul_le_mul_of_nonneg_left hle (by positivity : 0 ≤ 2 / μ)
  have hcancel : (2 / μ) * ((μ / 2) * (∑ i : Fin n, ‖U i - U_star i‖ ^ 2)) =
      ∑ i : Fin n, ‖U i - U_star i‖ ^ 2 := by
    field_simp [hμ.ne']
  linarith

/-- **Safe Edge Separation / Screening Theorem**:
let `R = √(2 * (P(U) - D(Z)) / μ)` be the certified Frobenius centroid error radius.
If `‖(B U)_e‖ > √2 * R`, then `(B U*)_e ≠ 0`, i.e., edge `e` cannot be fused at the optimum `U*`. -/
theorem safe_edge_separation (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    {μ : ℝ} (hμ : 0 < μ) (hmass_ge : ∀ i, μ ≤ mass i)
    {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (X U_star U : Fin n → E)
    (hmin : ∀ V : Fin n → E, primalObj src dst mass rad X U_star ≤ primalObj src dst mass rad X V)
    {Z : Fin m → E} (hZ : ∀ e, ‖Z e‖ ≤ rad e)
    (e : Fin m)
    (hsep : Real.sqrt 2 * Real.sqrt (2 * (primalObj src dst mass rad X U - dualObj src dst mass X Z) / μ) <
      ‖incidence src dst U e‖) :
    incidence src dst U_star e ≠ 0 := by
  intro hfused
  set gap := primalObj src dst mass rad X U - dualObj src dst mass X Z
  set R := Real.sqrt (2 * gap / μ)
  have hmass_pos : ∀ i, 0 < mass i := fun i => lt_of_lt_of_le hμ (hmass_ge i)
  have hgap_nn : 0 ≤ gap := sub_nonneg.mpr (weak_duality src dst hmass_pos X U hZ)
  have hR_sq : R ^ 2 = 2 * gap / μ := Real.sq_sqrt (by positivity)
  have hR_nn : 0 ≤ Real.sqrt 2 * R := by positivity
  by_cases hsd : src e = dst e
  · have hzero : incidence src dst U e = 0 := by
      unfold incidence
      rw [hsd, sub_self]
    rw [hzero, norm_zero] at hsep
    linarith
  · have hU_eq : U_star (src e) = U_star (dst e) := sub_eq_zero.mp hfused
    have hdiff : incidence src dst U e =
        (U (src e) - U_star (src e)) - (U (dst e) - U_star (dst e)) := by
      unfold incidence
      rw [hU_eq]
      abel
    have htri : ‖incidence src dst U e‖ ≤
        ‖U (src e) - U_star (src e)‖ + ‖U (dst e) - U_star (dst e)‖ := by
      rw [hdiff]
      exact norm_sub_le _ _
    have hsq_bound : ‖incidence src dst U e‖ ^ 2 ≤
        2 * (‖U (src e) - U_star (src e)‖ ^ 2 + ‖U (dst e) - U_star (dst e)‖ ^ 2) := by
      have h1 : ‖incidence src dst U e‖ ^ 2 ≤
          (‖U (src e) - U_star (src e)‖ + ‖U (dst e) - U_star (dst e)‖) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) htri 2
      have h2 : (‖U (src e) - U_star (src e)‖ + ‖U (dst e) - U_star (dst e)‖) ^ 2 ≤
          2 * (‖U (src e) - U_star (src e)‖ ^ 2 + ‖U (dst e) - U_star (dst e)‖ ^ 2) := by
        nlinarith [sq_nonneg (‖U (src e) - U_star (src e)‖ - ‖U (dst e) - U_star (dst e)‖)]
      exact h1.trans h2
    have hpair : ‖U (src e) - U_star (src e)‖ ^ 2 + ‖U (dst e) - U_star (dst e)‖ ^ 2 ≤
        ∑ i : Fin n, ‖U i - U_star i‖ ^ 2 := by
      have hsub : ({src e, dst e} : Finset (Fin n)) ⊆ Finset.univ := Finset.subset_univ _
      have := Finset.sum_le_sum_of_subset_of_nonneg (f := fun i => ‖U i - U_star i‖ ^ 2)
        hsub (fun i _ _ => sq_nonneg _)
      rwa [Finset.sum_pair hsd] at this
    have herr := center_error_bound src dst hμ hmass_ge hrad X U_star U hmin hZ
    have hR2 : (2 / μ) * gap = R ^ 2 := by
      rw [hR_sq]
      ring
    have hfinal_sq : ‖incidence src dst U e‖ ^ 2 ≤ (Real.sqrt 2 * R) ^ 2 := by
      calc
        ‖incidence src dst U e‖ ^ 2
            ≤ 2 * (‖U (src e) - U_star (src e)‖ ^ 2 + ‖U (dst e) - U_star (dst e)‖ ^ 2) := hsq_bound
        _ ≤ 2 * (∑ i : Fin n, ‖U i - U_star i‖ ^ 2) := by linarith
        _ ≤ 2 * ((2 / μ) * gap) := by linarith
        _ = 2 * R ^ 2 := by rw [hR2]
        _ = (Real.sqrt 2 * R) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    have hlt_sq : (Real.sqrt 2 * R) ^ 2 < ‖incidence src dst U e‖ ^ 2 :=
      pow_lt_pow_left₀ hsep hR_nn two_ne_zero
    linarith

end StrongConvexityAndScreening

end SsnalClustFormal
