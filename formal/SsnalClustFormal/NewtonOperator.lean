import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import SsnalClustFormal.Duality

/-!
# SSNAL Semismooth Newton Operator: Symmetry, Positive Definiteness, and Preconditioning

This module formalizes the linear-algebraic guarantees of the semismooth Newton linear system
in `ssnalclust.solvers._newton_operator` and `_ssn_step`:

* Clarke generalized Jacobian `clarkeProjL2 r q : E →ₗ[ℝ] E` of the Euclidean dual-ball
  projection `projL2Ball r` at `q`.
* **Symmetry** (`clarkeProjL2_symm`) and **Loewner Bounds** `0 ⪯ J_l2(r, q) ⪯ I`
  (`clarkeProjL2_quad_nonneg`, `clarkeProjL2_quad_le_norm_sq`).
* SSNAL Generalized Hessian quadratic form
  `H_quad(σ, U_dir) = ∑_i m_i ‖U_dir i‖² + σ ∑_e ⟪J_l2(r_e, q_e)(B U_dir e), B U_dir e⟫`.
* **Strict Positive Definiteness & Spectral Bounds** justifying Conjugate Gradient (`cg`)
  and descent directions in `_ssn_step`.
* **Fused-Laplacian Preconditioner Dominance**:
  `M_quad + σ L_fused_quad ≤ H_quad`, justifying sparse fused-Laplacian preconditioning.
-/

open scoped BigOperators RealInnerProductSpace

namespace SsnalClustFormal

section ClarkeJacobian

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Clarke generalized Jacobian selection `J_l2 r q : E →ₗ[ℝ] E` of `projL2Ball r` at `q`:
* `id` when `‖q‖ ≤ r`,
* `(r / ‖q‖) • (id - (1 / ‖q‖²) • q qᵀ)` when `‖q‖ > r`. -/
noncomputable def clarkeProjL2 (r : ℝ) (q : E) : E →ₗ[ℝ] E :=
  if ‖q‖ ≤ r then LinearMap.id
  else
    { toFun := fun h => (r / ‖q‖) • (h - (⟪q, h⟫ / ‖q‖ ^ 2) • q)
      map_add' := fun h₁ h₂ => by
        rw [inner_add_right, add_div, add_smul]
        have : h₁ + h₂ - ((⟪q, h₁⟫ / ‖q‖ ^ 2) • q + (⟪q, h₂⟫ / ‖q‖ ^ 2) • q) =
            (h₁ - (⟪q, h₁⟫ / ‖q‖ ^ 2) • q) + (h₂ - (⟪q, h₂⟫ / ‖q‖ ^ 2) • q) := by abel
        rw [this, smul_add]
      map_smul' := fun c h => by
        simp only [RingHom.id_apply, inner_smul_right, mul_div_assoc, smul_sub, smul_smul]
        congr 1
        · congr 1; ring
        · congr 1; ring }

lemma clarkeProjL2_apply_le {r : ℝ} {q : E} (hq : ‖q‖ ≤ r) (h : E) :
    clarkeProjL2 r q h = h := by
  simp [clarkeProjL2, hq]

lemma clarkeProjL2_apply_gt {r : ℝ} {q : E} (hq : r < ‖q‖) (h : E) :
    clarkeProjL2 r q h = (r / ‖q‖) • (h - (⟪q, h⟫ / ‖q‖ ^ 2) • q) := by
  have hnot : ¬ ‖q‖ ≤ r := not_le.mpr hq
  simp [clarkeProjL2, hnot]

/-- **Symmetry** of the Clarke generalized Jacobian `clarkeProjL2 r q`. -/
theorem clarkeProjL2_symm (r : ℝ) (q h₁ h₂ : E) :
    ⟪clarkeProjL2 r q h₁, h₂⟫ = ⟪h₁, clarkeProjL2 r q h₂⟫ := by
  rcases le_or_gt ‖q‖ r with hq | hq
  · rw [clarkeProjL2_apply_le hq, clarkeProjL2_apply_le hq]
  · rw [clarkeProjL2_apply_gt hq, clarkeProjL2_apply_gt hq]
    rw [inner_smul_left, inner_sub_left, inner_smul_left,
      inner_smul_right, inner_sub_right, inner_smul_right,
      real_inner_comm h₁ q]
    simp only [conj_trivial]
    ring

/-- Explicit quadratic form formula for `clarkeProjL2` outside the ball. -/
lemma clarkeProjL2_quad_gt {r : ℝ} {q : E} (hq : r < ‖q‖) (h : E) :
    ⟪clarkeProjL2 r q h, h⟫ = (r / ‖q‖) * (‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2) := by
  rw [clarkeProjL2_apply_gt hq, inner_smul_left, inner_sub_left, inner_smul_left,
    real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  ring

/-- **Loewner Lower Bound**: for `r ≥ 0`, `0 ≤ ⟪J_l2(r, q) h, h⟫`. -/
theorem clarkeProjL2_quad_nonneg {r : ℝ} (hr : 0 ≤ r) (q h : E) :
    0 ≤ ⟪clarkeProjL2 r q h, h⟫ := by
  rcases le_or_gt ‖q‖ r with hq | hq
  · rw [clarkeProjL2_apply_le hq, real_inner_self_eq_norm_sq]
    positivity
  · rw [clarkeProjL2_quad_gt hq]
    have hq_pos : 0 < ‖q‖ := lt_of_le_of_lt hr hq
    have hcs : ⟪q, h⟫ ^ 2 ≤ ‖q‖ ^ 2 * ‖h‖ ^ 2 := by
      have h1 := abs_real_inner_le_norm q h
      have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
      rw [sq_abs, mul_pow] at h2
      exact h2
    have hdiv : ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 ≤ ‖h‖ ^ 2 := by
      rw [div_le_iff₀ (sq_pos_of_pos hq_pos)]
      linarith
    exact mul_nonneg (div_nonneg hr hq_pos.le) (sub_nonneg.mpr hdiv)

/-- **Loewner Upper Bound**: for `r ≥ 0`, `⟪J_l2(r, q) h, h⟫ ≤ ‖h‖²`. -/
theorem clarkeProjL2_quad_le_norm_sq {r : ℝ} (hr : 0 ≤ r) (q h : E) :
    ⟪clarkeProjL2 r q h, h⟫ ≤ ‖h‖ ^ 2 := by
  rcases le_or_gt ‖q‖ r with hq | hq
  · rw [clarkeProjL2_apply_le hq, real_inner_self_eq_norm_sq]
  · rw [clarkeProjL2_quad_gt hq]
    have hq_pos : 0 < ‖q‖ := lt_of_le_of_lt hr hq
    have hratio_le : r / ‖q‖ ≤ 1 := (div_le_one hq_pos).2 hq.le
    have hratio_nn : 0 ≤ r / ‖q‖ := div_nonneg hr hq_pos.le
    have hcs : ⟪q, h⟫ ^ 2 ≤ ‖q‖ ^ 2 * ‖h‖ ^ 2 := by
      have h1 := abs_real_inner_le_norm q h
      have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
      rw [sq_abs, mul_pow] at h2
      exact h2
    have hterm_nn : 0 ≤ ‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 := by
      have hdiv : ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 ≤ ‖h‖ ^ 2 := by
        rw [div_le_iff₀ (sq_pos_of_pos hq_pos)]
        linarith
      linarith
    have hterm_le : ‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 ≤ ‖h‖ ^ 2 := by
      have : 0 ≤ ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 := by positivity
      linarith
    calc
      (r / ‖q‖) * (‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2)
          ≤ 1 * (‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2) := mul_le_mul_of_nonneg_right hratio_le hterm_nn
      _ = ‖h‖ ^ 2 - ⟪q, h⟫ ^ 2 / ‖q‖ ^ 2 := one_mul _
      _ ≤ ‖h‖ ^ 2 := hterm_le

end ClarkeJacobian

section SSNALHessian

variable {n m : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Mass quadratic form `M_quad(U_dir) = ∑_i m_i ‖U_dir i‖²`. -/
noncomputable def massQuad (mass : Fin n → ℝ) (U_dir : Fin n → E) : ℝ :=
  ∑ i : Fin n, mass i * ‖U_dir i‖ ^ 2

/-- SSNAL Generalized Hessian quadratic form:
`H_quad(σ, U_dir) = ∑_i m_i ‖U_dir i‖² + σ ∑_e ⟪J_l2(r_e, q_e)(B U_dir e), B U_dir e⟫`. -/
noncomputable def ssnalHessianQuad (src dst : Fin m → Fin n) (mass : Fin n → ℝ)
    (rad : Fin m → ℝ) (q : Fin m → E) (σ : ℝ) (U_dir : Fin n → E) : ℝ :=
  massQuad mass U_dir +
  σ * ∑ e : Fin m, ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e),
      incidence src dst U_dir e⟫

/-- **SSNAL Generalized Hessian Spectral Bounds**:
for `σ ≥ 0` and `∀ e, 0 ≤ rad e`,
`M_quad(U_dir) ≤ H_quad(σ, U_dir) ≤ M_quad(U_dir) + σ ∑_e ‖(B U_dir)_e‖²`. -/
theorem ssnalHessianQuad_bounds (src dst : Fin m → Fin n) (mass : Fin n → ℝ)
    {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e) (q : Fin m → E)
    {σ : ℝ} (hσ : 0 ≤ σ) (U_dir : Fin n → E) :
    massQuad mass U_dir ≤ ssnalHessianQuad src dst mass rad q σ U_dir ∧
    ssnalHessianQuad src dst mass rad q σ U_dir ≤
      massQuad mass U_dir + σ * ∑ e : Fin m, ‖incidence src dst U_dir e‖ ^ 2 := by
  unfold ssnalHessianQuad
  have hlow : 0 ≤ ∑ e : Fin m,
      ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ :=
    Finset.sum_nonneg fun e _ => clarkeProjL2_quad_nonneg (hrad e) _ _
  have hhigh : ∑ e : Fin m,
      ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ ≤
      ∑ e : Fin m, ‖incidence src dst U_dir e‖ ^ 2 :=
    Finset.sum_le_sum fun e _ => clarkeProjL2_quad_le_norm_sq (hrad e) _ _
  constructor
  · have : 0 ≤ σ * ∑ e : Fin m,
        ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ :=
      mul_nonneg hσ hlow
    linarith
  · have : σ * ∑ e : Fin m,
        ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ ≤
        σ * ∑ e : Fin m, ‖incidence src dst U_dir e‖ ^ 2 :=
      mul_le_mul_of_nonneg_left hhigh hσ
    linarith

/-- **SSNAL Generalized Hessian Strict Positive Definiteness (Zero Kernel)**:
for `σ ≥ 0`, `∀ i, mass i > 0`, and `∀ e, rad e ≥ 0`, `H_quad(σ, U_dir) = 0 → U_dir = 0`. -/
theorem ssnalHessianQuad_eq_zero_imp (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (q : Fin m → E) {σ : ℝ} (hσ : 0 ≤ σ) {U_dir : Fin n → E}
    (hzero : ssnalHessianQuad src dst mass rad q σ U_dir = 0) :
    U_dir = 0 := by
  have hlow := (ssnalHessianQuad_bounds src dst mass hrad q hσ U_dir).1
  have hmass_nn : ∀ i ∈ (Finset.univ : Finset (Fin n)), 0 ≤ mass i * ‖U_dir i‖ ^ 2 := by
    intro i _
    have hm : 0 < mass i := hmass i
    positivity
  have hsum_nn : 0 ≤ massQuad mass U_dir := Finset.sum_nonneg hmass_nn
  have hsum_zero : ∑ i : Fin n, mass i * ‖U_dir i‖ ^ 2 = 0 := by
    unfold massQuad at hlow hsum_nn
    linarith
  funext i
  have hi := (Finset.sum_eq_zero_iff_of_nonneg hmass_nn).mp hsum_zero i (Finset.mem_univ i)
  have hsq0 : ‖U_dir i‖ ^ 2 = 0 := (mul_eq_zero.mp hi).resolve_left (hmass i).ne'
  exact norm_eq_zero.mp (sq_eq_zero_iff.mp hsq0)

/-- **Strict Positivity on Nonzero Directions**:
if `U_dir ≠ 0`, then `0 < H_quad(σ, U_dir)`. -/
theorem ssnalHessianQuad_pos (src dst : Fin m → Fin n) {mass : Fin n → ℝ}
    (hmass : ∀ i, 0 < mass i) {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e)
    (q : Fin m → E) {σ : ℝ} (hσ : 0 ≤ σ) {U_dir : Fin n → E} (hne : U_dir ≠ 0) :
    0 < ssnalHessianQuad src dst mass rad q σ U_dir := by
  have hlow := (ssnalHessianQuad_bounds src dst mass hrad q hσ U_dir).1
  have hsum_nn : 0 ≤ massQuad mass U_dir :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hmass i).le (sq_nonneg _)
  have hnn : 0 ≤ ssnalHessianQuad src dst mass rad q σ U_dir := hsum_nn.trans hlow
  rcases hnn.eq_or_lt with heq | hlt
  · exact absurd (ssnalHessianQuad_eq_zero_imp src dst hmass hrad q hσ heq.symm) hne
  · exact hlt

/-- Active (fused) edge set `{e | ‖q e‖ ≤ rad e}` where `clarkeProjL2` equals the identity. -/
noncomputable def fusedEdges (rad : Fin m → ℝ) (q : Fin m → E) : Finset (Fin m) :=
  letI := Classical.decPred (fun e : Fin m => ‖q e‖ ≤ rad e)
  Finset.univ.filter (fun e => ‖q e‖ ≤ rad e)

/-- Fused-Laplacian quadratic form `L_fused_quad(U_dir) = ∑_{e ∈ Fused} ‖(B U_dir)_e‖²`. -/
noncomputable def fusedLaplacianQuad (src dst : Fin m → Fin n) (rad : Fin m → ℝ)
    (q : Fin m → E) (U_dir : Fin n → E) : ℝ :=
  ∑ e ∈ fusedEdges rad q, ‖incidence src dst U_dir e‖ ^ 2

/-- **Fused-Laplacian Preconditioner Dominance**:
`M_quad(U_dir) + σ L_fused_quad(U_dir) ≤ H_quad(σ, U_dir)`,
showing that the sparse fused-Laplacian preconditioner `M + σ L_fused` is a Loewner lower bound
for the full SSNAL generalized Hessian. -/
theorem fused_laplacian_preconditioner_dominance (src dst : Fin m → Fin n) (mass : Fin n → ℝ)
    {rad : Fin m → ℝ} (hrad : ∀ e, 0 ≤ rad e) (q : Fin m → E)
    {σ : ℝ} (hσ : 0 ≤ σ) (U_dir : Fin n → E) :
    massQuad mass U_dir + σ * fusedLaplacianQuad src dst rad q U_dir ≤
      ssnalHessianQuad src dst mass rad q σ U_dir := by
  unfold ssnalHessianQuad fusedLaplacianQuad
  have hsub : fusedEdges rad q ⊆ Finset.univ := Finset.subset_univ _
  have hsum_fused :
      ∑ e ∈ fusedEdges rad q, ‖incidence src dst U_dir e‖ ^ 2 =
        ∑ e ∈ fusedEdges rad q,
          ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ := by
    refine Finset.sum_congr rfl fun e he => ?_
    have hle : ‖q e‖ ≤ rad e := by
      unfold fusedEdges at he
      exact (Finset.mem_filter.mp he).2
    rw [clarkeProjL2_apply_le hle, real_inner_self_eq_norm_sq]
  have hsum_le :
      ∑ e ∈ fusedEdges rad q,
          ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ ≤
        ∑ e : Fin m,
          ⟪clarkeProjL2 (rad e) (q e) (incidence src dst U_dir e), incidence src dst U_dir e⟫ :=
    Finset.sum_le_sum_of_subset_of_nonneg hsub (fun e _ _ => clarkeProjL2_quad_nonneg (hrad e) _ _)
  rw [hsum_fused]
  have := mul_le_mul_of_nonneg_left hsum_le hσ
  linarith

end SSNALHessian

end SsnalClustFormal
