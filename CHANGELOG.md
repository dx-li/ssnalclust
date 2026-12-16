# Changelog

## 0.2.0 — 2026-12-16

### Highlights

- **Lean 4 formal verification**: Added a machine-checked Lean 4 + Mathlib
  formalization (`formal/SsnalClustFormal/`, 62 theorems and lemmas across 4
  modules, 0 `sorry`s) covering $L_2$/$L_1$ Moreau decompositions and KKT
  equivalence (`Moreau.lean`), graph adjoint identity, weak duality, Fenchel
  slack, `center_error_bound`, and safe edge separation (`Duality.lean`),
  Clarke Jacobian bounds, strict PD of the SSNAL Hessian, and fused-Laplacian
  preconditioner dominance (`NewtonOperator.lean`), and observed-range box
  clipping and exact boxed dual slacks for missing-data clustering
  (`MissingBox.lean`).
- **P0 correctness & numerical fixes**: Fixed critical solver, certificate,
  estimator validation, and edge-case bugs uncovered during the full
  mathematical and code audit.
- **State-of-the-art solver & modeling upgrades**:
  - Fused-Laplacian sparse LU preconditioning with adaptive augmented
    Lagrangian penalty $\sigma$ in SSNAL.
  - Generalized-loss SSNAL solver for Huber, Bernoulli-logistic, and Poisson
    fidelities alongside PDHG.
  - Adaptive gradient restart (O'Donoghue–Candès) in FAMA.
  - Over-relaxed ADMM ($\alpha = 1.6$) with cached sparse Cholesky/LU
    factorizations.
  - Residual-balanced Chambolle–Pock (Algorithm 2) and diagonal
    preconditioning in PDHG.
  - Safe primal-dual gap screening (`safe_screen_edges`, `safe_screen_features`)
    certifying exact non-merged edges and active/inactive features.
  - Scale-invariant `bandwidth="median"` heuristic across kNN and MST graph
    builders.
- **Agent-native interfaces**: Added machine-readable capability discovery
  (`describe_capabilities`, `list_solvers`), structured JSON/dict serialization
  (`result_to_dict`, `result_to_json`, `StatusCode`), the `ssnalclust` CLI
  (`capabilities`, `fit`, `path`, `doctor`), and repository agent guides
  (`AGENTS.md`, `llms.txt`).
- **Documentation & empirical studies**: Rewrote human-first documentation
  (`README.md`, `docs/index.md`, `docs/api_compatibility.md`,
  `docs/newton_operator.md`) and shipped all previously unreleased scientific
  validation suites, galleries, streaming paths, and certificate audits below.

### Included from 0.1.0–0.2.0 development cycle

- Add offline real-data galleries with figures and saved diagnostics for all
  classical solver/norm combinations, missing entries, feature-sparse
  clustering, biclustering, and Huber/logistic/Poisson fidelities. Exercise
  reduced gallery runs in Linux and installed-wheel platform CI, and clarify
  model-specific certificates and illustrative parameter choices.

- Evaluate corrected partition stability with a frozen simulation protocol,
  independent saved-array audits and explicit degenerate/no-selection gates.
  Preserve Gaussian-control and overlap failures instead of introducing an
  unvalidated public selector.

- Add lazy `iter_path_summaries` for cluster transitions and numerical
  certificates without retaining the full path. Preserve `summarize_path`
  as the list interface, now including available certificates.

- Preserve original data and recorded artifact bytes on Windows checkouts,
  with provenance regressions and stable Python-source line endings.

- Compute held-out MSE with scaled residuals, rejecting invalid scores before
  selection or refitting, and clarify nonunique-imputation semantics.
  Add a frozen training-only Wine holdout study with saved edge duals,
  independent certificate audits, and a retained singleton-selection outcome.

- Release obsolete warm-start buffers and prior yielded results in streamed
  paths before computing the next point, preserving mutation-safe snapshots.
  Measure native memory for streamed versus retained 8–256-point paths, with
  exact numerical parity checks and portable checkpoint audits.

- Add a frozen Optical Digits protocol, offline data with attribution, atomic
  checkpoints, retained full-data fits and cross-checks, and figures showing
  graph sensitivity and a silhouette selection failure.

- Add Windows and macOS installed-wheel CI, scientific user workflows and
  isolated distribution checks, with retained environment and test evidence.

- Extend scalability evidence with graph-weight and centroid-movement
  diagnostics, direct edge fusion, and completed-point certificates that
  survive path timeouts; measure high-dimensional fits and paths.

- Add a strict Sphinx/MyST documentation build with generated public API
  reference, isolated wheel/source installation checks, release guidance,
  and scientific issue templates.

- Reduce temporary-array work in SSNAL Newton products and normalize edge
  vectors before evaluating their projection Jacobians, avoiding finite-input
  norm overflow and underflow.

- Compare with an executed, pinned R/C cvxclustr reference using independent
  certificates; preserve raw outputs, inaccurate stopping cases, and CI
  regressions without adding R as a runtime dependency.

- Certify missing-data objective gaps using an equivalent observed-range box,
  while retaining original KKT checks and avoiding artificial ridge penalties.
- Validate label tolerances before fitting alternative model estimators.
- Add broader estimator checks and reproducible nonconvex-geometry recovery
  experiments with explicit oracle tuning and known-cluster-count limitations.

- Reuse prepared data, graphs, and a bounded ADMM factorization cache across
  solves; stream paths without accumulating histories.
- Use inexact ALM tolerances that avoid oversolving early SSNAL subproblems.
- Add stable quadratic Fenchel gaps and a numerical centroid-error bound.
- Require primal-dual gap and KKT checks for structured and generalized
  models, using the actual fidelity conjugate and feasible dual variables.
- Make diagnostic cadence configurable while always checking returned results.
- Collapse exact duplicate centroids before label graph traversal.
- Add a scientific guide, executed path gallery, and process-isolated
  scalability evidence through 10,000 samples.

## 0.1.0 development baseline

Merged PR #2 repairs the original SSNAL prototype and introduces the initial
scientific Python package, model families, estimator interfaces, independent
numerical tests, examples and CI. No PyPI release has been published.
