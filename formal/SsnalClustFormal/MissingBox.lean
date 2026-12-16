import Mathlib.Analysis.Normed.Field.Basic
import Mathlib.Analysis.Normed.Group.Constructions
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Missing-Data Observed-Range Box Equivalence and Boxed Fenchel Slacks

This module formalizes the mathematical foundation of `ssnalclust.missing.solve_missing`:

* Coordinatewise clipping `clip L H x = max L (min H x)` for `L ≤ H`.
* **Clipping Non-Expansiveness**: `|clip L H a - clip L H b| ≤ |a - b|`, implying that
  clipping every coordinate does not increase the `l1`, `l2`, or `linf` norm of any
  centroid difference `U_i - U_j`.
* **Observed-Data Fidelity Non-Increase**: if `L ≤ x ≤ H`, then `(clip L H u - x)² ≤ (u - x)²`.
* **Missing-Data Box Equivalence**: clipping all coordinates to the per-component (or global)
  observed range `[L, H]` never increases the masked convex clustering objective for `l1`, `l2`,
  and `linf` penalties.
* **Boxed Fenchel-Slack Nonnegativity**:
  - Unconstrained observed entry: `(1/2) (u - x + btz)² ≥ 0`.
  - Boxed observed entry (matching `missing.py:159-165`):
    `0.5 * δ² + δ * (disp + btz) ≥ 0` where `disp = clip (L - x) (H - x) (-btz)` and
    `δ = (u - x) - disp`.
  - Unobserved entry in `[L, H]` (matching `missing.py:161-166`):
    `-btz * u + max (btz * L) (btz * H) ≥ 0` and `btz * (u - (if 0 ≤ btz then L else H)) ≥ 0`.
-/

open scoped BigOperators

namespace SsnalClustFormal

section Clipping

/-- Coordinatewise clipping of `x` to `[L, H]`. -/
def clip (L H x : ℝ) : ℝ :=
  max L (min H x)

/-- `clip L H x` lies in `[L, H]` whenever `L ≤ H`. -/
theorem clip_mem_Icc {L H : ℝ} (hLH : L ≤ H) (x : ℝ) :
    L ≤ clip L H x ∧ clip L H x ≤ H := by
  unfold clip
  exact ⟨le_max_left L _, max_le hLH (min_le_left H x)⟩

/-- `clip L H` fixes every point already in `[L, H]`. -/
theorem clip_eq_self {L H x : ℝ} (hLx : L ≤ x) (hxH : x ≤ H) :
    clip L H x = x := by
  unfold clip
  rw [min_eq_right hxH, max_eq_right hLx]

/-- Monotonicity of `clip L H`. -/
theorem clip_mono {L H a b : ℝ} (hab : a ≤ b) :
    clip L H a ≤ clip L H b := by
  unfold clip
  exact max_le_max_left L (min_le_min_left H hab)

private lemma clip_sub_le_sub {L H a b : ℝ} (hLH : L ≤ H) (hab : b ≤ a) :
    clip L H a - clip L H b ≤ a - b := by
  unfold clip
  rcases le_or_gt a H with haH | haH
  · rw [min_eq_right haH, min_eq_right (hab.trans haH)]
    rcases le_or_gt L b with hLb | hLb
    · rw [max_eq_right (hLb.trans hab), max_eq_right hLb]
    · rw [max_eq_left hLb.le]
      rcases le_or_gt L a with hLa | hLa
      · rw [max_eq_right hLa]; linarith
      · rw [max_eq_left hLa.le]; linarith
  · rw [min_eq_left haH.le, max_eq_right hLH]
    rcases le_or_gt b H with hbH | hbH
    · rw [min_eq_right hbH]
      rcases le_or_gt L b with hLb | hLb
      · rw [max_eq_right hLb]; linarith
      · rw [max_eq_left hLb.le]; linarith
    · rw [min_eq_left hbH.le, max_eq_right hLH]; linarith

/-- **Clipping Non-Expansiveness**: for `L ≤ H`, `|clip L H a - clip L H b| ≤ |a - b|`. -/
theorem clip_nonexpansive {L H : ℝ} (hLH : L ≤ H) (a b : ℝ) :
    |clip L H a - clip L H b| ≤ |a - b| := by
  rcases le_total b a with hba | hab
  · have hmono : clip L H b ≤ clip L H a := clip_mono hba
    rw [abs_of_nonneg (sub_nonneg.mpr hmono), abs_of_nonneg (sub_nonneg.mpr hba)]
    exact clip_sub_le_sub hLH hba
  · have hmono : clip L H a ≤ clip L H b := clip_mono hab
    rw [abs_sub_comm (clip L H a), abs_sub_comm a b,
      abs_of_nonneg (sub_nonneg.mpr hmono), abs_of_nonneg (sub_nonneg.mpr hab)]
    exact clip_sub_le_sub hLH hab

/-- **Observed-Data Fidelity Non-Increase**:
if `L ≤ x ≤ H`, then `(clip L H u - x)² ≤ (u - x)²`. -/
theorem clip_sq_dist_le {L H x : ℝ} (hLx : L ≤ x) (hxH : x ≤ H) (u : ℝ) :
    (clip L H u - x) ^ 2 ≤ (u - x) ^ 2 := by
  have h1 : |clip L H u - x| ≤ |u - x| := by
    calc
      |clip L H u - x| = |clip L H u - clip L H x| := by rw [clip_eq_self hLx hxH]
      _ ≤ |u - x| := clip_nonexpansive (hLx.trans hxH) u x
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
  rwa [sq_abs, sq_abs] at h2

end Clipping

section VectorNorms

variable {d : ℕ}

/-- Coordinatewise vector clipping with per-feature bounds `L, H : Fin d → ℝ`. -/
def clipVec (L H : Fin d → ℝ) (u : Fin d → ℝ) : Fin d → ℝ :=
  fun k => clip (L k) (H k) (u k)

/-- Vector `l1` norm on `Fin d → ℝ`. -/
def l1Norm (v : Fin d → ℝ) : ℝ :=
  ∑ k : Fin d, |v k|

/-- Vector `l2` (Euclidean) norm on `Fin d → ℝ`. -/
noncomputable def l2Norm (v : Fin d → ℝ) : ℝ :=
  Real.sqrt (∑ k : Fin d, (v k) ^ 2)

/-- Vector `linf` (supremum) norm on `Fin d → ℝ`. -/
noncomputable def linfNorm (v : Fin d → ℝ) : ℝ :=
  ‖v‖

/-- Clipping does not increase the `l1` distance between two vectors. -/
theorem l1Norm_clipVec_sub_le {L H : Fin d → ℝ} (hLH : ∀ k, L k ≤ H k) (u v : Fin d → ℝ) :
    l1Norm (fun k => clipVec L H u k - clipVec L H v k) ≤ l1Norm (fun k => u k - v k) := by
  unfold l1Norm clipVec
  exact Finset.sum_le_sum fun k _ => clip_nonexpansive (hLH k) (u k) (v k)

/-- Clipping does not increase the `l2` distance between two vectors. -/
theorem l2Norm_clipVec_sub_le {L H : Fin d → ℝ} (hLH : ∀ k, L k ≤ H k) (u v : Fin d → ℝ) :
    l2Norm (fun k => clipVec L H u k - clipVec L H v k) ≤ l2Norm (fun k => u k - v k) := by
  unfold l2Norm clipVec
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun k _ => ?_
  have h1 := clip_nonexpansive (hLH k) (u k) (v k)
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
  rwa [sq_abs, sq_abs] at h2

/-- Clipping does not increase the `linf` distance between two vectors. -/
theorem linfNorm_clipVec_sub_le {L H : Fin d → ℝ} (hLH : ∀ k, L k ≤ H k) (u v : Fin d → ℝ) :
    linfNorm (fun k => clipVec L H u k - clipVec L H v k) ≤ linfNorm (fun k => u k - v k) := by
  unfold linfNorm clipVec
  rw [pi_norm_le_iff_of_nonneg (norm_nonneg _)]
  intro k
  calc
    ‖clip (L k) (H k) (u k) - clip (L k) (H k) (v k)‖
        = |clip (L k) (H k) (u k) - clip (L k) (H k) (v k)| := Real.norm_eq_abs _
    _ ≤ |u k - v k| := clip_nonexpansive (hLH k) (u k) (v k)
    _ = ‖(fun j => u j - v j) k‖ := (Real.norm_eq_abs _).symm
    _ ≤ ‖fun j => u j - v j‖ := norm_le_pi_norm (fun j => u j - v j) k

end VectorNorms

section MissingObjective

variable {n m d : ℕ}

/-- Masked convex clustering objective with arbitrary edge-norm penalty `pen : (Fin d → ℝ) → ℝ`:
`P_missing(U) = (1/2) ∑_{obs i k} (U i k - X i k)² + ∑_e rad e * pen (U (src e) - U (dst e))`. -/
noncomputable def maskedPrimalObj (src dst : Fin m → Fin n) (rad : Fin m → ℝ)
    (obs : Fin n → Fin d → Bool) (X : Fin n → Fin d → ℝ)
    (pen : (Fin d → ℝ) → ℝ) (U : Fin n → Fin d → ℝ) : ℝ :=
  (1 / 2 : ℝ) * (∑ i : Fin n, ∑ k : Fin d, if obs i k then (U i k - X i k) ^ 2 else 0) +
  ∑ e : Fin m, rad e * pen (fun k => U (src e) k - U (dst e) k)

/-- **General Missing-Data Box Equivalence**:
for any penalty `pen` that is non-increasing under coordinatewise magnitude reduction,
clipping every entry `U i k` to a per-component box `[L i k, H i k]` containing all observed
entries and constant across every positive-weight edge never increases `maskedPrimalObj`. -/
theorem maskedPrimalObj_clip_le (src dst : Fin m → Fin n) {rad : Fin m → ℝ}
    (hrad : ∀ e, 0 ≤ rad e)
    (obs : Fin n → Fin d → Bool) (X : Fin n → Fin d → ℝ)
    {pen : (Fin d → ℝ) → ℝ}
    (hpen : ∀ v w : Fin d → ℝ, (∀ k, |v k| ≤ |w k|) → pen v ≤ pen w)
    (L H : Fin n → Fin d → ℝ)
    (hLH : ∀ i k, L i k ≤ H i k)
    (hobs : ∀ i k, obs i k = true → L i k ≤ X i k ∧ X i k ≤ H i k)
    (hcomp : ∀ e, 0 < rad e → ∀ k, L (src e) k = L (dst e) k ∧ H (src e) k = H (dst e) k)
    (U : Fin n → Fin d → ℝ) :
    maskedPrimalObj src dst rad obs X pen (fun i k => clip (L i k) (H i k) (U i k)) ≤
      maskedPrimalObj src dst rad obs X pen U := by
  unfold maskedPrimalObj
  have hfid :
      ∑ i : Fin n, ∑ k : Fin d,
          (if obs i k then (clip (L i k) (H i k) (U i k) - X i k) ^ 2 else 0) ≤
        ∑ i : Fin n, ∑ k : Fin d, (if obs i k then (U i k - X i k) ^ 2 else 0) := by
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => ?_
    cases h : obs i k
    · simp
    · simp only [ite_true]
      have ⟨hLx, hxH⟩ := hobs i k h
      exact clip_sq_dist_le hLx hxH (U i k)
  have hfusion :
      ∑ e : Fin m, rad e *
          pen (fun k => clip (L (src e) k) (H (src e) k) (U (src e) k) -
              clip (L (dst e) k) (H (dst e) k) (U (dst e) k)) ≤
        ∑ e : Fin m, rad e * pen (fun k => U (src e) k - U (dst e) k) := by
    refine Finset.sum_le_sum fun e _ => ?_
    rcases (hrad e).eq_or_lt with h0 | hpos
    · rw [← h0, zero_mul, zero_mul]
    · refine mul_le_mul_of_nonneg_left ?_ hpos.le
      refine hpen _ _ fun k => ?_
      have ⟨hL_eq, hH_eq⟩ := hcomp e hpos k
      rw [hL_eq, hH_eq]
      exact clip_nonexpansive (hLH (dst e) k) (U (src e) k) (U (dst e) k)
  linarith

/-- **Missing-Data Box Equivalence for `l1` Penalty**. -/
theorem maskedPrimalObj_clip_le_l1 (src dst : Fin m → Fin n) {rad : Fin m → ℝ}
    (hrad : ∀ e, 0 ≤ rad e) (obs : Fin n → Fin d → Bool) (X : Fin n → Fin d → ℝ)
    (L H : Fin n → Fin d → ℝ) (hLH : ∀ i k, L i k ≤ H i k)
    (hobs : ∀ i k, obs i k = true → L i k ≤ X i k ∧ X i k ≤ H i k)
    (hcomp : ∀ e, 0 < rad e → ∀ k, L (src e) k = L (dst e) k ∧ H (src e) k = H (dst e) k)
    (U : Fin n → Fin d → ℝ) :
    maskedPrimalObj src dst rad obs X l1Norm (fun i k => clip (L i k) (H i k) (U i k)) ≤
      maskedPrimalObj src dst rad obs X l1Norm U :=
  maskedPrimalObj_clip_le src dst hrad obs X
    (fun _ _ h => Finset.sum_le_sum fun k _ => h k) L H hLH hobs hcomp U

/-- **Missing-Data Box Equivalence for `l2` Penalty**. -/
theorem maskedPrimalObj_clip_le_l2 (src dst : Fin m → Fin n) {rad : Fin m → ℝ}
    (hrad : ∀ e, 0 ≤ rad e) (obs : Fin n → Fin d → Bool) (X : Fin n → Fin d → ℝ)
    (L H : Fin n → Fin d → ℝ) (hLH : ∀ i k, L i k ≤ H i k)
    (hobs : ∀ i k, obs i k = true → L i k ≤ X i k ∧ X i k ≤ H i k)
    (hcomp : ∀ e, 0 < rad e → ∀ k, L (src e) k = L (dst e) k ∧ H (src e) k = H (dst e) k)
    (U : Fin n → Fin d → ℝ) :
    maskedPrimalObj src dst rad obs X l2Norm (fun i k => clip (L i k) (H i k) (U i k)) ≤
      maskedPrimalObj src dst rad obs X l2Norm U := by
  refine maskedPrimalObj_clip_le src dst hrad obs X ?_ L H hLH hobs hcomp U
  intro v w h
  unfold l2Norm
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun k _ => ?_
  have hsq := pow_le_pow_left₀ (abs_nonneg _) (h k) 2
  rwa [sq_abs, sq_abs] at hsq

/-- **Missing-Data Box Equivalence for `linf` Penalty**. -/
theorem maskedPrimalObj_clip_le_linf (src dst : Fin m → Fin n) {rad : Fin m → ℝ}
    (hrad : ∀ e, 0 ≤ rad e) (obs : Fin n → Fin d → Bool) (X : Fin n → Fin d → ℝ)
    (L H : Fin n → Fin d → ℝ) (hLH : ∀ i k, L i k ≤ H i k)
    (hobs : ∀ i k, obs i k = true → L i k ≤ X i k ∧ X i k ≤ H i k)
    (hcomp : ∀ e, 0 < rad e → ∀ k, L (src e) k = L (dst e) k ∧ H (src e) k = H (dst e) k)
    (U : Fin n → Fin d → ℝ) :
    maskedPrimalObj src dst rad obs X linfNorm (fun i k => clip (L i k) (H i k) (U i k)) ≤
      maskedPrimalObj src dst rad obs X linfNorm U := by
  refine maskedPrimalObj_clip_le src dst hrad obs X ?_ L H hLH hobs hcomp U
  intro v w h
  unfold linfNorm
  rw [pi_norm_le_iff_of_nonneg (norm_nonneg _)]
  intro k
  calc
    ‖v k‖ = |v k| := Real.norm_eq_abs _
    _ ≤ |w k| := h k
    _ = ‖w k‖ := (Real.norm_eq_abs _).symm
    _ ≤ ‖w‖ := norm_le_pi_norm w k

end MissingObjective

section BoxedFenchelSlack

/-- **Observed Entry Unconstrained Fenchel Slack**:
`s = u - x + btz` satisfies `(1/2) s² ≥ 0`, with exact Fenchel-Young identity. -/
theorem observed_unconstrained_slack_nonneg (u x btz : ℝ) :
    0 ≤ (1 / 2 : ℝ) * (u - x + btz) ^ 2 := by
  positivity

/-- Exact Fenchel-Young decomposition for an observed entry constrained to `[L, H]`,
matching `missing.py:159-165` and `182`:
letting `disp = clip (L - x) (H - x) (-btz)` and `δ = (u - x) - disp`,
`(1/2) (u - x)² + btz * u - (btz * x + (1/2) disp² + btz * disp) = (1/2) δ² + δ * (disp + btz)`. -/
theorem observed_boxed_slack_eq (L H u x btz : ℝ) :
    let disp := clip (L - x) (H - x) (-btz)
    let δ := (u - x) - disp
    (1 / 2 : ℝ) * (u - x) ^ 2 + btz * u - (btz * x + (1 / 2 : ℝ) * disp ^ 2 + btz * disp) =
      (1 / 2 : ℝ) * δ ^ 2 + δ * (disp + btz) := by
  dsimp only
  ring

/-- **Observed Boxed Fenchel-Slack Nonnegativity** (exact formula in `missing.py:159-164`):
for `L ≤ u ≤ H`, `0 ≤ (1/2) δ² + δ * (disp + btz)`. -/
theorem observed_boxed_slack_nonneg {L H u : ℝ} (hLu : L ≤ u) (huH : u ≤ H)
    (x btz : ℝ) :
    let disp := clip (L - x) (H - x) (-btz)
    let δ := (u - x) - disp
    0 ≤ (1 / 2 : ℝ) * δ ^ 2 + δ * (disp + btz) := by
  dsimp only
  have hLH : L - x ≤ H - x := by linarith
  have hprod : 0 ≤ ((u - x) - clip (L - x) (H - x) (-btz)) * (clip (L - x) (H - x) (-btz) + btz) := by
    unfold clip
    rcases le_or_gt (-btz) (H - x) with hhi | hhi
    · rw [min_eq_right hhi]
      rcases le_or_gt (L - x) (-btz) with hlo | hlo
      · rw [max_eq_right hlo]
        have : -btz + btz = 0 := by ring
        rw [this, mul_zero]
      · rw [max_eq_left hlo.le]
        have h1 : 0 ≤ (u - x) - (L - x) := by linarith
        have h2 : 0 ≤ (L - x) + btz := by linarith
        exact mul_nonneg h1 h2
    · rw [min_eq_left hhi.le, max_eq_right hLH]
      have h1 : (u - x) - (H - x) ≤ 0 := by linarith
      have h2 : (H - x) + btz ≤ 0 := by linarith
      exact mul_nonneg_of_nonpos_of_nonpos h1 h2
  have hsq : 0 ≤ (1 / 2 : ℝ) * ((u - x) - clip (L - x) (H - x) (-btz)) ^ 2 := by positivity
  linarith

/-- **Unobserved Boxed Fenchel-Slack Nonnegativity** (support-function form):
for `u ∈ [L, H]`, `0 ≤ -btz * u + max (btz * L) (btz * H)`. -/
theorem unobserved_box_slack_nonneg {L H u : ℝ} (hLu : L ≤ u) (huH : u ≤ H) (btz : ℝ) :
    0 ≤ -btz * u + max (btz * L) (btz * H) := by
  rcases le_or_gt 0 btz with h | h
  · have : btz * u ≤ btz * H := mul_le_mul_of_nonneg_left huH h
    have : btz * H ≤ max (btz * L) (btz * H) := le_max_right _ _
    linarith
  · have : btz * u ≤ btz * L := mul_le_mul_of_nonpos_left hLu h.le
    have : btz * L ≤ max (btz * L) (btz * H) := le_max_left _ _
    linarith

/-- **Unobserved Boxed Fenchel-Slack Nonnegativity** (signed-target form in `missing.py:161-165`):
for `u ∈ [L, H]`, `0 ≤ btz * (u - (if 0 ≤ btz then L else H))`, and this equals the support
function slack `-(-btz) * u + max ((-btz) * L) ((-btz) * H)`. -/
theorem unobserved_box_target_slack_nonneg {L H u : ℝ} (hLu : L ≤ u) (huH : u ≤ H) (btz : ℝ) :
    0 ≤ btz * (u - if 0 ≤ btz then L else H) := by
  split_ifs with h
  · exact mul_nonneg h (sub_nonneg.mpr hLu)
  · push Not at h
    exact mul_nonneg_of_nonpos_of_nonpos h.le (sub_nonpos.mpr huH)

/-- Exact equivalence between the signed-target slack in `missing.py:161-165` and the
box support-function slack `-(-btz) * u + max ((-btz) * L) ((-btz) * H)`. -/
theorem unobserved_box_target_slack_eq {L H : ℝ} (hLH : L ≤ H) (u btz : ℝ) :
    btz * (u - if 0 ≤ btz then L else H) =
      -(-btz) * u + max ((-btz) * L) ((-btz) * H) := by
  split_ifs with h
  · have hle : (-btz) * H ≤ (-btz) * L := mul_le_mul_of_nonpos_left hLH (by linarith)
    rw [max_eq_left hle]
    ring
  · push Not at h
    have hle : (-btz) * L ≤ (-btz) * H := mul_le_mul_of_nonneg_left hLH (by linarith)
    rw [max_eq_right hle]
    ring

end BoxedFenchelSlack

end SsnalClustFormal
