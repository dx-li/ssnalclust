# Formal Verification of `ssnalclust` in Lean 4 + Mathlib

Machine-checked Lean 4 proofs (toolchain `leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) of the core optimization, duality, semismooth Newton, and missing-data box theorems underlying `ssnalclust`.

All proofs compile with **zero `sorry`s** and **zero custom axioms** (relying only on standard Lean/Mathlib axioms: `propext`, `Classical.choice`, `Quot.sound`).

## Building

```bash
cd formal
lake update
lake exe cache get
lake build
```

## Module & Theorem Mapping to `src/ssnalclust/`

### 1. `SsnalClustFormal/Moreau.lean` — Proximal Calculus, Moreau Decomposition & Scale Invariance

Formalized in an arbitrary real inner product space `E` (and on `ℝ` for coordinatewise `l1`).

| Lean Theorem | Mathematical Statement | Python Codebase Correspondence |
|---|---|---|
| `moreau_decomp_l2` | `proxL2 r v + projL2Ball r v = v` | `src/ssnalclust/prox.py`: `prox_norm`, `project_dual` |
| `norm_projL2Ball_le`, `projL2Ball_eq_self` | `‖projL2Ball r v‖ ≤ r` for `r ≥ 0`; identity inside the ball | `src/ssnalclust/prox.py`: `project_dual` (`penalty="l2"`) |
| `proxL2_min`, `proxL2_strict_min`, `proxL2_unique_min` | `proxL2 r v` is the unique minimizer of `u ↦ ½‖u - v‖² + r‖u‖` | `src/ssnalclust/prox.py`: `prox_norm` (`penalty="l2"`) |
| `projL2Ball_scale_invariance`, `dual_prox_scale_invariance`, `proxL2_scale_eq` | `v - σ • proxL2 (r / σ) (σ⁻¹ • v) = projL2Ball r v` for `σ > 0` | `src/ssnalclust/prox.py`: `project_dual` docstring; `src/ssnalclust/solvers.py`: `_reduced`, `_solve_prepared` (SSNAL/ADMM dual update without scaling radius by `σ`) |
| `kkt_edge_residual_eq`, `kkt_edge_equiv`, `kkt_edge_iff_subgrad` | `d - proxL2 r (d + z) = projL2Ball r (d + z) - z`, `d = proxL2 r (d + z) ↔ z = projL2Ball r (d + z) ↔ ‖z‖ ≤ r ∧ ⟪z, d⟫ = r‖d‖` | `src/ssnalclust/solvers.py`: `_diagnostics` (edge subgradient KKT residual); `src/ssnalclust/generalized.py`: `_generalized_diagnostics`; `src/ssnalclust/missing.py`: `solve_missing.diagnostics` |
| `moreau_decomp_l1`, `abs_clipBox_le`, `softThresh_min`, `softThresh_unique_min`, `kkt_edge_residual_l1_eq`, `kkt_edge_l1_equiv` | 1D `l1` soft-thresholding & `[-r, r]` box projection Moreau decomposition, optimality, and KKT equivalence | `src/ssnalclust/prox.py`: `project_dual` (`penalty="l1"`), `prox_norm` (`penalty="l1"`) |

### 2. `SsnalClustFormal/Duality.lean` — Graph Adjoint, Fenchel Duality, KKT & Safe Screening

Formalized on any finite weighted graph (`Fin n` nodes, `Fin m` edges, positive node masses `mass i > 0`, nonnegative edge radii `rad e ≥ 0`) with node features in any real inner product space `E`.

| Lean Theorem | Mathematical Statement | Python Codebase Correspondence |
|---|---|---|
| `graph_adjoint_identity` | `∑ e, ⟪(B U)_e, Z_e⟫ = ∑ i, ⟪U_i, (Bᵀ Z)_i⟫` | `src/ssnalclust/solvers.py`: `_diagnostics` (`<B X, Z> = <X, Bᵀ Z>` dual objective); `src/ssnalclust/generalized.py`: `_generalized_diagnostics` (Huber dual) |
| `fenchel_slack_identity` | `P(U) - D(Z) = ½ ∑_i (1/m_i) ‖m_i(U_i - X_i) + (Bᵀ Z)_i‖² + ∑_e (r_e‖(B U)_e‖ - ⟪Z_e, (B U)_e⟫)` | `src/ssnalclust/solvers.py`: `_diagnostics` (cancellation-free Fenchel gap formula) |
| `weak_duality` | `∀ e, ‖Z_e‖ ≤ r_e → D(Z) ≤ P(U)` | `src/ssnalclust/solvers.py`: `_diagnostics` (`dual_objective ≤ objective`) |
| `kkt_zero_gap_iff`, `kkt_zero_gap_prox_iff` | For dual-feasible `Z`, `P(U) = D(Z)` iff node stationarity and edge complementarity (equivalently `Z_e = projL2Ball r_e ((B U)_e + Z_e)`) hold | `src/ssnalclust/solvers.py`: `_diagnostics`, `_solve_prepared` (stopping criterion on gap and KKT residual) |
| `primalObj_strong_convex`, `primalObj_quadratic_growth`, `center_error_bound_le_gap`, `center_error_bound` | `(μ/2) ∑_i ‖U_i - U*_i‖² ≤ P(U) - P(U*) ≤ P(U) - D(Z)` and `∑_i ‖U_i - U*_i‖² ≤ (2/μ)(P(U) - D(Z))` | `src/ssnalclust/solvers.py`: `SolverResult.center_error_bound` (`sqrt(2 * gap / strong_convexity)`) |
| `safe_edge_separation` | If `‖(B U)_e‖ > √2 · √(2(P(U) - D(Z))/μ)`, then `(B U*)_e ≠ 0` | Certified safe edge-separation / non-fusion screening from `SolverResult.center_error_bound` |

### 3. `SsnalClustFormal/NewtonOperator.lean` — SSNAL Generalized Hessian & Preconditioning

Formalized for the Clarke generalized Jacobian `clarkeProjL2` of `projL2Ball` and the full SSNAL Newton operator `M + σ Bᵀ J B`.

| Lean Theorem | Mathematical Statement | Python Codebase Correspondence |
|---|---|---|
| `clarkeProjL2_symm` | `⟪J_l2(r, q) h₁, h₂⟫ = ⟪h₁, J_l2(r, q) h₂⟫` | `src/ssnalclust/solvers.py`: `_newton_operator` (symmetry required by Conjugate Gradient `cg`) |
| `clarkeProjL2_quad_nonneg`, `clarkeProjL2_quad_le_norm_sq` | `0 ≤ ⟪J_l2(r, q) h, h⟫ ≤ ‖h‖²` for `r ≥ 0` | `src/ssnalclust/solvers.py`: `_newton_operator` (`0 ⪯ J ⪯ I` Loewner bounds) |
| `ssnalHessianQuad_bounds`, `ssnalHessianQuad_eq_zero_imp`, `ssnalHessianQuad_pos` | `M_quad ≤ H_quad(σ) ≤ M_quad + σ ∑_e ‖(B d)_e‖²`, and `H_quad(σ, d) > 0` for `d ≠ 0` | `src/ssnalclust/solvers.py`: `_newton_operator`, `_ssn_step` (strict positive definiteness of the CG linear system and descent guarantee) |
| `fused_laplacian_preconditioner_dominance` | `M_quad + σ L_fused_quad ≤ H_quad(σ)` on `Fused = {e \| ‖q_e‖ ≤ r_e}` | `src/ssnalclust/solvers.py`: `_newton_operator` (fused-Laplacian sparse LU preconditioner dominance) |

### 4. `SsnalClustFormal/MissingBox.lean` — Missing-Data Observed-Range Box & Dual Slacks

Formalized on `Fin n → Fin d → ℝ` with arbitrary observation masks and per-component boxes.

| Lean Theorem | Mathematical Statement | Python Codebase Correspondence |
|---|---|---|
| `clip_mem_Icc`, `clip_eq_self`, `clip_mono`, `clip_nonexpansive` | `|clip L H a - clip L H b| ≤ |a - b|` for `L ≤ H` | `src/ssnalclust/missing.py`: `solve_missing` (coordinatewise box projection `np.clip`) |
| `l1Norm_clipVec_sub_le`, `l2Norm_clipVec_sub_le`, `linfNorm_clipVec_sub_le` | Coordinatewise clipping does not increase `l1`, `l2`, or `linf` edge differences | `src/ssnalclust/missing.py`: `solve_missing` (`penalty ∈ {"l1", "l2", "linf"}`) |
| `clip_sq_dist_le` | `L ≤ x ≤ H → (clip L H u - x)² ≤ (u - x)²` | `src/ssnalclust/missing.py`: `solve_missing` (observed-entry squared error non-increase) |
| `maskedPrimalObj_clip_le`, `maskedPrimalObj_clip_le_l1`, `maskedPrimalObj_clip_le_l2`, `maskedPrimalObj_clip_le_linf` | `P_missing(clip U) ≤ P_missing(U)` under per-component observed-range boxes | `src/ssnalclust/missing.py`: `MissingResult`, `solve_missing` (observed-range box equivalence) |
| `observed_unconstrained_slack_nonneg`, `observed_boxed_slack_eq`, `observed_boxed_slack_nonneg` | Exact boxed observed-entry Fenchel-Young slack `½ δ² + δ(disp + btz) ≥ 0` | `src/ssnalclust/missing.py`: `solve_missing.diagnostics` (observed `data_slack` and `dual_objective`) |
| `unobserved_box_slack_nonneg`, `unobserved_box_target_slack_nonneg`, `unobserved_box_target_slack_eq` | `-btz · u + max(btz · L, btz · H) ≥ 0` and `btz · (u - target) ≥ 0` for `u ∈ [L, H]` | `src/ssnalclust/missing.py`: `solve_missing.diagnostics` (unobserved `missing_target` and `data_slack`) |
