# AGENTS.md — Developer & Agent Guide for `ssnalclust`

`ssnalclust` is a sparse convex clustering library for Python with primal-dual optimality certificates, scikit-learn estimators, safe gap screening, a JSON-capable CLI, and machine-checked Lean 4 proofs of its core mathematical guarantees.

## Repository Layout

```text
ssnalclust/
├── src/ssnalclust/        # Production package (NumPy, SciPy, scikit-learn only)
│   ├── __init__.py        # Public API exports (__all__)
│   ├── __main__.py        # `python -m ssnalclust` entrypoint
│   ├── cli.py             # CLI subcommands: capabilities, fit, path, doctor
│   ├── estimator.py       # ConvexClustering, convex_clustering_path, iter_convex_clustering_path
│   ├── generalized.py     # solve_generalized (SSNAL & PDHG for Huber/logistic/Poisson), GeneralizedResult
│   ├── graph.py           # graph_from_weights, k_neighbors_graph (bandwidth="median" supported)
│   ├── graph_extra.py     # connected_k_neighbors_graph, minimum_spanning_tree_graph, self_tuning_graph
│   ├── legacy.py          # Deprecated column-oriented SSNAL compatibility wrapper
│   ├── missing.py         # solve_missing (PDHG + observed-range box dual), MissingResult
│   ├── model_estimators.py# Missing-, Generalized-, Sparse-, and ConvexBiclustering estimators
│   ├── path.py            # summarize_path, iter_path_summaries
│   ├── problem.py         # ConvexClusteringProblem (reusable incidence, centering, ADMM factorization)
│   ├── prox.py            # Overflow-safe row_norms, frobenius_norm, project_dual, prox_norm, penalty_value
│   ├── registry.py        # describe_capabilities(), list_solvers()
│   ├── screening.py       # safe_screen_edges, safe_screen_features, Edge/FeatureScreeningResult
│   ├── selection.py       # select_gamma (held-out entry MSE), SelectionResult
│   ├── serialization.py   # StatusCode, result_to_dict, result_to_json, compact summaries & repr
│   ├── solvers.py         # solve (SSNAL, ADMM, AMA, FAMA), _newton_operator, _diagnostics, SolverResult
│   └── structured.py      # solve_sparse, solve_biclustering (PDHG), StructuredResult
├── formal/                # Lean 4 + Mathlib formal verification (0 sorrys)
│   └── SsnalClustFormal/  # Moreau.lean, Duality.lean, NewtonOperator.lean, MissingBox.lean
├── tests/                 # Pytest suite (analytic checks, CVXPY oracles, estimator checks, CLI)
├── docs/                  # Sphinx + MyST documentation
└── examples/              # Runnable scripts and clustering-path gallery generator
```

## Non-Negotiable Invariants

1. **Data layout**: All modern APIs use `(n_samples, n_features)` (samples in rows). Only the deprecated `SSNAL` wrapper in `legacy.py` uses columns as samples.
2. **Graph representation**: `weights` is a symmetric, finite, nonnegative `(n_samples, n_samples)` dense or sparse adjacency with zero diagonal. Zero means absent edge. `graph_from_weights` builds oriented CSR incidence `B` with `+1` at `i`, `-1` at `j` (`i < j`), ordered lexicographically.
3. **Graph defaults differ intentionally**:
   - `ConvexClustering(weights=None)` builds a sparse Gaussian kNN graph (`k_neighbors_graph`).
   - Low-level `solve(weights=None)` and `convex_clustering_path(weights=None)` use a complete unit-weight graph.
   - `solve_missing` / `MissingConvexClustering` require an explicit `weights` matrix.
4. **Certified diagnostics**:
   - Dual variables are always projected onto exact feasible balls (`project_dual`) before computing objectives or gaps.
   - Duality gaps use cancellation-free nonnegative Fenchel slack decompositions (never raw `primal - dual` subtraction alone) and the exact graph adjoint identity `<X, B^T Z> = <B X, Z>`.
   - `converged=True` requires **both** `relative_gap <= tol` **and** `kkt_residual <= tol` evaluated on the actually returned floating-point arrays.
   - Strong-convexity error bound: `||U - U*||_F <= sqrt(2 * gap / strong_convexity)` (`center_error_bound`).
5. **Numerical safety**:
   - Use `row_norms` and `frobenius_norm` from `prox.py` to avoid squaring overflow/underflow.
   - Reject booleans wherever numeric scalars are expected (`isinstance(val, (bool, np.bool_))`).
   - Validate parameters (including `cluster_tol`) before mutating estimator state or invoking optimizers.
6. **Zero runtime bloat**: Runtime dependencies are strictly `numpy`, `scipy`, and `scikit-learn`. `cvxpy` is a test oracle only, never imported at runtime.
7. **Transductive estimators**: Clustering estimators do not define `predict()`. Keep all estimators compliant with `tests/test_all_estimator_checks.py`.

## Formal Verification (`formal/`)

The `formal/` directory contains machine-checked Lean 4 + Mathlib proofs (`leanprover/lean4:v4.36.0`, 62 theorems/lemmas across 4 modules, 0 `sorry`s, standard axioms only):

- `formal/SsnalClustFormal/Moreau.lean` (23 theorems): L2/L1 Moreau decompositions, scale invariance of `project_dual`, KKT proximal equivalence.
- `formal/SsnalClustFormal/Duality.lean` (11 theorems/lemmas): Graph adjoint identity, Fenchel slack identity, weak duality, KKT zero-gap equivalence, strong convexity, `center_error_bound`, and `safe_edge_separation`.
- `formal/SsnalClustFormal/NewtonOperator.lean` (10 theorems/lemmas): Clarke generalized Jacobian symmetry & `[0, I]` Loewner bounds, SSNAL Hessian strict positive definiteness, and fused-Laplacian sparse LU preconditioner dominance.
- `formal/SsnalClustFormal/MissingBox.lean` (18 theorems): Coordinatewise observed-range box clipping non-increase for `l1`/`l2`/`linf` and exact boxed observed/unobserved dual slacks.

Rebuild proofs with:
```bash
cd formal && lake build
```

## Agent-Native API & CLI Contracts

- **Discovery**: Call `ssnalclust.describe_capabilities()` or `ssnalclust.list_solvers(model=..., penalty=...)` to inspect supported models, solvers, penalties, losses, certificates, and Lean proofs without scraping code.
- **Structured serialization**: Every result object (`SolverResult`, `MissingResult`, `GeneralizedResult`, `StructuredResult`, `SelectionResult`, `EdgeScreeningResult`, `FeatureScreeningResult`) implements:
  - `.to_dict(include_arrays=False)` — replaces raw arrays with compact `{shape, dtype, size, l2_norm, min, max}` descriptors and summarizes `history` as `history_length` to keep payloads small.
  - `.to_json(include_arrays=False, indent=None)` — strict RFC 8259 JSON (`NaN`/`Inf` encoded as `null`).
  - `.summary()` and compact `__repr__` — never dump raw `(n, d)` arrays.
  - `.status_code` (`StatusCode`: `"converged"`, `"stagnated"`, `"max_iter"`, `"precision_limit"`, `"failed"`) on optimization and selection results.
- **CLI**:
  ```bash
  ssnalclust capabilities --json
  ssnalclust fit data.csv --gamma 0.5 --bandwidth median --screen --json
  ssnalclust fit missing.csv --model missing --gamma 0.5 --json
  ssnalclust path data.npy --gammas 0.1,0.5,1.0 --json
  ssnalclust doctor --json
  ```

## Development & Verification Commands

```bash
# Run full test suite (all tests must pass)
.venv/bin/pytest -q

# Lint (line length 100; select E4, E7, E9, F, I)
.venv/bin/ruff check src tests

# Reinstall editable after changing pyproject.toml entrypoints
uv pip install --python .venv/bin/python --no-deps -e .

# Build Sphinx documentation (when docs extra is installed)
.venv/bin/python -m sphinx -b html -W --keep-going docs build/docs/html
```
