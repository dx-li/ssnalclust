import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Moreau Decomposition, Proximal Optimality, and Scale Invariance

This module formalizes the proximal calculus underlying `ssnalclust.prox` and the
KKT subgradient residuals in `ssnalclust.solvers`, `ssnalclust.generalized`, and
`ssnalclust.missing`:

* Euclidean (`l2`) dual-ball projection `projL2Ball` and group-lasso proximal map `proxL2`
  in an arbitrary real inner product space `E`.
* Exact Moreau decomposition `proxL2 r v + projL2Ball r v = v`.
* Dual-ball feasibility and optimality (`proxL2 r v` is the unique minimizer of
  `u ↦ (1/2) * ‖u - v‖^2 + r * ‖u‖` for `r ≥ 0`).
* Scale invariance of the dual projection (`v - σ • proxL2 (r / σ) (σ⁻¹ • v) = projL2Ball r v`),
  preventing the historical SSNAL bug where the dual ball radius was erroneously scaled by `σ`.
* Cancellation-free KKT edge subgradient equivalence
  `d - proxL2 r (d + z) = projL2Ball r (d + z) - z` and its exact characterization of the
  norm subdifferential `z ∈ r ∂‖d‖`.
* One-dimensional `l1` soft-thresholding and `[-r, r]` box projection Moreau decomposition
  and optimality.
-/

open scoped RealInnerProductSpace

namespace SsnalClustFormal

section L2Prox

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Projection of `v` onto the closed Euclidean ball of radius `r`. -/
noncomputable def projL2Ball (r : ℝ) (v : E) : E :=
  if ‖v‖ ≤ r then v else (r / ‖v‖) • v

/-- Proximal operator of `u ↦ r * ‖u‖`, defined via Moreau decomposition. -/
noncomputable def proxL2 (r : ℝ) (v : E) : E :=
  v - projL2Ball r v

/-- Objective minimized by `proxL2 r v`: `u ↦ (1/2) ‖u - v‖² + r ‖u‖`. -/
noncomputable def proxObjL2 (r : ℝ) (v u : E) : ℝ :=
  (1 / 2 : ℝ) * ‖u - v‖ ^ 2 + r * ‖u‖

/-- **Moreau Decomposition** for the Euclidean norm and its dual ball. -/
theorem moreau_decomp_l2 (r : ℝ) (v : E) :
    proxL2 r v + projL2Ball r v = v := by
  simp [proxL2]

/-- Inside the closed `r`-ball, `projL2Ball r` is the identity. -/
theorem projL2Ball_eq_self {r : ℝ} {v : E} (hv : ‖v‖ ≤ r) :
    projL2Ball r v = v := by
  simp [projL2Ball, hv]

/-- Inside the closed `r`-ball, `proxL2 r` vanishes. -/
theorem proxL2_eq_zero {r : ℝ} {v : E} (hv : ‖v‖ ≤ r) :
    proxL2 r v = 0 := by
  simp [proxL2, projL2Ball, hv]

/-- **Dual Ball Feasibility**: for `r ≥ 0`, `‖projL2Ball r v‖ ≤ r`. -/
theorem norm_projL2Ball_le {r : ℝ} (hr : 0 ≤ r) (v : E) :
    ‖projL2Ball r v‖ ≤ r := by
  unfold projL2Ball
  split_ifs with h
  · exact h
  · have hv : 0 < ‖v‖ := lt_of_le_of_lt hr (lt_of_not_ge h)
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hr hv.le),
      div_mul_cancel₀ _ hv.ne']

/-- Exact complementary slackness between `projL2Ball r v` and `proxL2 r v`. -/
theorem inner_projL2Ball_proxL2 {r : ℝ} (hr : 0 ≤ r) (v : E) :
    ⟪projL2Ball r v, proxL2 r v⟫ = r * ‖proxL2 r v‖ := by
  unfold proxL2 projL2Ball
  split_ifs with h
  · simp
  · have hv : 0 < ‖v‖ := lt_of_le_of_lt hr (lt_of_not_ge h)
    have hlt : r < ‖v‖ := lt_of_not_ge h
    have hcoeff : 0 ≤ 1 - r / ‖v‖ := by
      have : r / ‖v‖ ≤ 1 := (div_le_one hv).2 hlt.le
      linarith
    have hv_sub : v - (r / ‖v‖) • v = (1 - r / ‖v‖) • v := by
      rw [sub_smul, one_smul]
    rw [hv_sub, inner_smul_left, inner_smul_right, real_inner_self_eq_norm_sq,
      norm_smul, Real.norm_eq_abs, abs_of_nonneg hcoeff]
    simp only [conj_trivial]
    field_simp [hv.ne']

/-- Exact Bregman/proximal excess identity for `proxObjL2`. -/
theorem proxObjL2_sub_eq {r : ℝ} (hr : 0 ≤ r) (v u : E) :
    proxObjL2 r v u - proxObjL2 r v (proxL2 r v) =
      (1 / 2 : ℝ) * ‖u - proxL2 r v‖ ^ 2 + (r * ‖u‖ - ⟪projL2Ball r v, u⟫) := by
  unfold proxObjL2
  set p := proxL2 r v
  set z := projL2Ball r v
  have hpv : p - v = -z := by
    have := moreau_decomp_l2 r v
    change p + z = v at this
    calc
      p - v = p - (p + z) := by rw [this]
      _ = -z := by abel
  have huv : u - v = (u - p) - z := by
    have := moreau_decomp_l2 r v
    change p + z = v at this
    calc
      u - v = u - (p + z) := by rw [this]
      _ = (u - p) - z := by abel
  have hsq : ‖u - v‖ ^ 2 = ‖u - p‖ ^ 2 - 2 * ⟪u - p, z⟫ + ‖z‖ ^ 2 := by
    rw [huv, norm_sub_sq_real]
  have hpv_sq : ‖p - v‖ ^ 2 = ‖z‖ ^ 2 := by
    rw [hpv, norm_neg]
  have hinner : ⟪u - p, z⟫ = ⟪z, u⟫ - r * ‖p‖ := by
    rw [inner_sub_left, real_inner_comm z u, real_inner_comm z p,
      inner_projL2Ball_proxL2 hr v]
  rw [hsq, hpv_sq, hinner]
  ring

/-- **Proximal Optimality**: for `r ≥ 0`, `proxL2 r v` minimizes `proxObjL2 r v`. -/
theorem proxL2_min {r : ℝ} (hr : 0 ≤ r) (v u : E) :
    proxObjL2 r v (proxL2 r v) ≤ proxObjL2 r v u := by
  have hdiff := proxObjL2_sub_eq hr v u
  have hcs : ⟪projL2Ball r v, u⟫ ≤ r * ‖u‖ :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (norm_projL2Ball_le hr v) (norm_nonneg u))
  have hsq : 0 ≤ (1 / 2 : ℝ) * ‖u - proxL2 r v‖ ^ 2 := by positivity
  linarith

/-- **Strict Proximal Optimality**: any point `u ≠ proxL2 r v` has strictly larger objective. -/
theorem proxL2_strict_min {r : ℝ} (hr : 0 ≤ r) {v u : E} (hne : u ≠ proxL2 r v) :
    proxObjL2 r v (proxL2 r v) < proxObjL2 r v u := by
  have hdiff := proxObjL2_sub_eq hr v u
  have hcs : ⟪projL2Ball r v, u⟫ ≤ r * ‖u‖ :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (norm_projL2Ball_le hr v) (norm_nonneg u))
  have hpos : 0 < ‖u - proxL2 r v‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hne)
  have hsq : 0 < (1 / 2 : ℝ) * ‖u - proxL2 r v‖ ^ 2 := by positivity
  linarith

/-- **Unique Minimizer Characterization** of `proxL2 r v`. -/
theorem proxL2_unique_min {r : ℝ} (hr : 0 ≤ r) {v u₀ : E}
    (hmin : ∀ u : E, proxObjL2 r v u₀ ≤ proxObjL2 r v u) :
    u₀ = proxL2 r v := by
  by_contra hne
  have h1 := proxL2_strict_min hr hne
  have h2 := hmin (proxL2 r v)
  linarith

/-- **Positive Homogeneity of Dual-Ball Projection**:
`σ • projL2Ball (r / σ) (σ⁻¹ • v) = projL2Ball r v` for all `σ > 0`. -/
theorem projL2Ball_scale_invariance {r σ : ℝ} (hσ : 0 < σ) (v : E) :
    σ • projL2Ball (r / σ) (σ⁻¹ • v) = projL2Ball r v := by
  by_cases hv0 : v = 0
  · subst hv0
    unfold projL2Ball
    split_ifs <;> simp
  · have hv : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv0
    unfold projL2Ball
    have hnorm : ‖σ⁻¹ • v‖ = σ⁻¹ * ‖v‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hσ)]
    have hiff : ‖σ⁻¹ • v‖ ≤ r / σ ↔ ‖v‖ ≤ r := by
      rw [hnorm, div_eq_inv_mul]
      exact mul_le_mul_iff_right₀ (inv_pos.mpr hσ)
    by_cases h : ‖v‖ ≤ r
    · have h' : ‖σ⁻¹ • v‖ ≤ r / σ := hiff.mpr h
      simp only [h', h, ↓reduceIte]
      rw [smul_smul, mul_inv_cancel₀ hσ.ne', one_smul]
    · have h' : ¬ ‖σ⁻¹ • v‖ ≤ r / σ := fun hc => h (hiff.mp hc)
      simp only [h', h, ↓reduceIte]
      rw [hnorm, smul_smul, smul_smul]
      congr 1
      field_simp [hσ.ne', hv]

/-- **Scale-Invariance of Dual Prox** (the exact theorem preventing historical SSNAL bug #1
where the dual projection radius was erroneously multiplied by `σ`):
for all `σ > 0`, `v - σ • proxL2 (r / σ) (σ⁻¹ • v) = projL2Ball r v`. -/
theorem dual_prox_scale_invariance {r σ : ℝ} (hσ : 0 < σ) (v : E) :
    v - σ • proxL2 (r / σ) (σ⁻¹ • v) = projL2Ball r v := by
  unfold proxL2
  rw [smul_sub, smul_smul, mul_inv_cancel₀ hσ.ne', one_smul,
    projL2Ball_scale_invariance hσ v]
  abel

/-- Equivalent scaling identity for `proxL2`:
`σ • proxL2 (r / σ) (σ⁻¹ • v) = proxL2 r v` for all `σ > 0`. -/
theorem proxL2_scale_eq {r σ : ℝ} (hσ : 0 < σ) (v : E) :
    σ • proxL2 (r / σ) (σ⁻¹ • v) = proxL2 r v := by
  have h := dual_prox_scale_invariance (r := r) hσ v
  unfold proxL2
  rw [← h]
  abel

/-- **Cancellation-Free KKT Edge Subgradient Identity**
(verifying the fix to Bug 2.3 in `solvers.py`, `generalized.py`, and `missing.py`):
`d - proxL2 r (d + z) = projL2Ball r (d + z) - z`. -/
theorem kkt_edge_residual_eq (r : ℝ) (d z : E) :
    d - proxL2 r (d + z) = projL2Ball r (d + z) - z := by
  unfold proxL2
  abel

/-- **KKT Edge Fixed-Point Equivalence**:
`d = proxL2 r (d + z) ↔ z = projL2Ball r (d + z)`. -/
theorem kkt_edge_equiv (r : ℝ) (d z : E) :
    d = proxL2 r (d + z) ↔ z = projL2Ball r (d + z) := by
  have h := kkt_edge_residual_eq r d z
  constructor
  · intro hd
    have h0 : projL2Ball r (d + z) - z = 0 := by
      rw [← h]
      exact sub_eq_zero.mpr hd
    exact (sub_eq_zero.mp h0).symm
  · intro hz
    have h0 : d - proxL2 r (d + z) = 0 := by
      rw [h]
      exact sub_eq_zero.mpr hz.symm
    exact sub_eq_zero.mp h0

/-- **Subdifferential Equivalence for the Euclidean Norm**:
for `r ≥ 0`, `z = projL2Ball r (d + z)` if and only if `‖z‖ ≤ r` and `⟪z, d⟫ = r * ‖d‖`. -/
theorem kkt_edge_iff_subgrad {r : ℝ} (hr : 0 ≤ r) (d z : E) :
    z = projL2Ball r (d + z) ↔ ‖z‖ ≤ r ∧ ⟪z, d⟫ = r * ‖d‖ := by
  constructor
  · intro hz
    have hd : d = proxL2 r (d + z) := (kkt_edge_equiv r d z).mpr hz
    refine ⟨?_, ?_⟩
    · rw [hz]
      exact norm_projL2Ball_le hr (d + z)
    · have hcomp := inner_projL2Ball_proxL2 hr (d + z)
      rwa [← hz, ← hd] at hcomp
  · rintro ⟨hz_norm, hpair⟩
    have hd_min : ∀ u : E, proxObjL2 r (d + z) d ≤ proxObjL2 r (d + z) u := by
      intro u
      unfold proxObjL2
      have h1 : d - (d + z) = -z := by abel
      have h2 : u - (d + z) = (u - d) - z := by abel
      rw [h1, norm_neg, h2, norm_sub_sq_real]
      have hinner : ⟪u - d, z⟫ = ⟪z, u⟫ - r * ‖d‖ := by
        rw [inner_sub_left, real_inner_comm z u, real_inner_comm z d, hpair]
      rw [hinner]
      have hcs : ⟪z, u⟫ ≤ r * ‖u‖ :=
        (real_inner_le_norm z u).trans (mul_le_mul_of_nonneg_right hz_norm (norm_nonneg u))
      have hsq : 0 ≤ (1 / 2 : ℝ) * ‖u - d‖ ^ 2 := by positivity
      linarith
    have hd : d = proxL2 r (d + z) := proxL2_unique_min hr hd_min
    exact (kkt_edge_equiv r d z).mp hd

end L2Prox

section L1Prox

/-- Projection of a scalar `x` onto the symmetric box `[-r, r]`. -/
def clipBox (r x : ℝ) : ℝ :=
  max (-r) (min r x)

/-- One-dimensional `l1` soft-thresholding operator `softThresh r x = x - clipBox r x`. -/
def softThresh (r x : ℝ) : ℝ :=
  x - clipBox r x

/-- One-dimensional `l1` proximal objective `u ↦ (1/2) (u - x)² + r |u|`. -/
noncomputable def proxObjL1 (r x u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (u - x) ^ 2 + r * |u|

/-- **1D Moreau Decomposition** for `l1` soft-thresholding and box projection. -/
theorem moreau_decomp_l1 (r x : ℝ) :
    softThresh r x + clipBox r x = x := by
  simp [softThresh]

/-- **Box Feasibility**: for `r ≥ 0`, `|clipBox r x| ≤ r`. -/
theorem abs_clipBox_le {r : ℝ} (hr : 0 ≤ r) (x : ℝ) :
    |clipBox r x| ≤ r := by
  unfold clipBox
  rw [abs_le]
  constructor
  · exact le_max_left (-r) _
  · exact max_le (by linarith) (min_le_left r x)

/-- Complementary slackness for 1D soft-thresholding and box projection. -/
theorem clipBox_mul_softThresh {r : ℝ} (hr : 0 ≤ r) (x : ℝ) :
    clipBox r x * softThresh r x = r * |softThresh r x| := by
  unfold softThresh clipBox
  rcases le_or_gt x r with hxr | hxr
  · rw [min_eq_right hxr]
    rcases le_or_gt (-r) x with hrx | hrx
    · rw [max_eq_right hrx]
      simp
    · rw [max_eq_left hrx.le]
      have hneg : x - (-r) ≤ 0 := by linarith
      rw [abs_of_nonpos hneg]
      ring
  · rw [min_eq_left hxr.le, max_eq_right (by linarith : -r ≤ r)]
    have hpos : 0 ≤ x - r := by linarith
    rw [abs_of_nonneg hpos]

/-- Exact 1D Bregman excess identity for `proxObjL1`. -/
theorem proxObjL1_sub_eq {r : ℝ} (hr : 0 ≤ r) (x u : ℝ) :
    proxObjL1 r x u - proxObjL1 r x (softThresh r x) =
      (1 / 2 : ℝ) * (u - softThresh r x) ^ 2 + (r * |u| - clipBox r x * u) := by
  unfold proxObjL1
  have hcomp := clipBox_mul_softThresh hr x
  have hsub : softThresh r x - x = -clipBox r x := by
    unfold softThresh
    ring
  have hdecomp : u - x = (u - softThresh r x) - clipBox r x := by
    unfold softThresh
    ring
  rw [hsub, hdecomp]
  linarith [hcomp]

/-- **1D Soft-Thresholding Optimality**: for `r ≥ 0`, `softThresh r x` minimizes `proxObjL1 r x`. -/
theorem softThresh_min {r : ℝ} (hr : 0 ≤ r) (x u : ℝ) :
    proxObjL1 r x (softThresh r x) ≤ proxObjL1 r x u := by
  have hdiff := proxObjL1_sub_eq hr x u
  have hmul : clipBox r x * u ≤ r * |u| := by
    calc
      clipBox r x * u ≤ |clipBox r x * u| := le_abs_self _
      _ = |clipBox r x| * |u| := abs_mul _ _
      _ ≤ r * |u| := mul_le_mul_of_nonneg_right (abs_clipBox_le hr x) (abs_nonneg u)
  have hsq : 0 ≤ (1 / 2 : ℝ) * (u - softThresh r x) ^ 2 := by positivity
  linarith

/-- **1D Soft-Thresholding Uniqueness**: `softThresh r x` is the unique minimizer of `proxObjL1 r x`. -/
theorem softThresh_unique_min {r : ℝ} (hr : 0 ≤ r) {x u₀ : ℝ}
    (hmin : ∀ u : ℝ, proxObjL1 r x u₀ ≤ proxObjL1 r x u) :
    u₀ = softThresh r x := by
  by_contra hne
  have hdiff := proxObjL1_sub_eq hr x u₀
  have hmul : clipBox r x * u₀ ≤ r * |u₀| := by
    calc
      clipBox r x * u₀ ≤ |clipBox r x * u₀| := le_abs_self _
      _ = |clipBox r x| * |u₀| := abs_mul _ _
      _ ≤ r * |u₀| := mul_le_mul_of_nonneg_right (abs_clipBox_le hr x) (abs_nonneg u₀)
  have hpos : 0 < (u₀ - softThresh r x) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have h2 := hmin (softThresh r x)
  linarith

/-- **1D Cancellation-Free KKT Residual Identity**:
`d - softThresh r (d + z) = clipBox r (d + z) - z`. -/
theorem kkt_edge_residual_l1_eq (r d z : ℝ) :
    d - softThresh r (d + z) = clipBox r (d + z) - z := by
  unfold softThresh
  ring

/-- **1D KKT Fixed-Point Equivalence**:
`d = softThresh r (d + z) ↔ z = clipBox r (d + z)`. -/
theorem kkt_edge_l1_equiv (r d z : ℝ) :
    d = softThresh r (d + z) ↔ z = clipBox r (d + z) := by
  have h := kkt_edge_residual_l1_eq r d z
  constructor <;> intro h' <;> linarith

end L1Prox

end SsnalClustFormal
