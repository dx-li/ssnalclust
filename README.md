# ssnalclust

`ssnalclust` is a Python library for convex clustering with certified sparse solvers, scikit-learn estimators, safe gap screening, and a JSON-capable CLI. Given observations $X \in \mathbb{R}^{n \times d}$ (samples in rows), positive fidelity weights $m_i > 0$, symmetric nonnegative graph weights $w_{ij} \ge 0$, fusion strength $\gamma \ge 0$, and edge norm $q \in \{1, 2, \infty\}$, it solves:

$$\min_{U \in \mathbb{R}^{n \times d}} \; \frac{1}{2}\sum_{i=1}^{n} m_i \|U_i - X_i\|_2^2 \;+\; \gamma \sum_{i < j} w_{ij} \|U_i - U_j\|_q$$

Every fit returns independently verified primal-dual optimality certificates (`gap`, `relative_gap`, `kkt_residual`) and, for strongly convex objectives, a rigorous Frobenius centroid error bound $\|U - U^*\|_F \le \sqrt{2\,\text{gap} / \min_i m_i}$.

## Quick start

```python
import numpy as np
from ssnalclust import ConvexClustering

X = np.array([[0.0, 0.0], [0.1, 0.2], [4.0, 4.0], [4.2, 4.1]])
model = ConvexClustering(gamma=0.5, bandwidth="median").fit(X)
print("labels:     ", model.labels_)
print("centroids:  ", np.round(model.centers_, 3))
print("error bound:", f"{model.result_.center_error_bound:.2e}")
```

`ConvexClustering` follows standard scikit-learn conventions (`fit`, `fit_predict`, `get_params`, `set_params`, `clone`, and `Pipeline` integration) and builds a sparse Gaussian $k$-nearest-neighbor graph by default (`bandwidth="median"` sets the scale to the median $k$NN distance). Because convex clustering estimates all observation centroids jointly, it is transductive and does not define out-of-sample `predict`.

## Installation

Requires Python 3.10+ with NumPy, SciPy, and scikit-learn:

```bash
pip install .
# Development, tests (with CVXPY verification oracles), and linting:
pip install -e ".[dev]"
pytest -q
```

## Models & solvers

| Model family | Function & Estimator | Solvers | Losses / Penalties | Certificates |
| --- | --- | --- | --- | --- |
| **Complete data** | `solve`, `ConvexClusteringProblem`, `ConvexClustering` | `ssnal` (default), `admm`, `ama`, `fama` | Squared; `l2` (`ssnal`), `l1`/`l2`/`linf` (others) | Fenchel duality gap, KKT residual, `center_error_bound` |
| **Missing entries** | `solve_missing`, `MissingConvexClustering` | `pdhg` | Masked squared; `l1`, `l2`, `linf` | Observed-range box duality gap, KKT residual |
| **Generalized losses** | `solve_generalized`, `GeneralizedConvexClustering` | `ssnal` (default for `l2`), `pdhg` | `huber`, `logistic`, `poisson`; `l1`/`l2`/`linf` | Loss-specific Fenchel conjugate gap, KKT residual |
| **Feature-sparse** | `solve_sparse`, `SparseConvexClustering` | `pdhg` | Column-centered squared + group-lasso; `l2` | Structured primal-dual gap, KKT residual, `center_error_bound` |
| **Biclustering** | `solve_biclustering`, `ConvexBiclustering` | `pdhg` | Row & column convex fusion; `l2` | Structured primal-dual gap, KKT residual, `center_error_bound` |
| **Safe gap screening** | `safe_screen_edges`, `safe_screen_features` | Post-solve certificate | Complete (`l2` edges) & Sparse (features) | Exact global non-fusion ($U_i^* \ne U_j^*$) and zero-feature ($U_{:,j}^* = 0$) masks |

Solver highlights:
- **`ssnal`**: Semismooth Newton Augmented Lagrangian with matrix-free generalized Hessians, fused-Laplacian sparse LU preconditioning, and adaptive penalty updates — supporting both complete squared loss and generalized losses (`huber`, `logistic`, `poisson`).
- **`admm`**: Over-relaxed ADMM ($\alpha = 1.6$) with cached sparse Cholesky/LU factorization across regularization paths.
- **`fama` / `ama`**: Dual projected gradient with FISTA momentum and O'Donoghue–Candès adaptive gradient restart.
- **`pdhg`**: Chambolle–Pock primal-dual hybrid gradient with diagonal preconditioning and residual-balanced step sizes.

Additional graph builders include `k_neighbors_graph`, `connected_k_neighbors_graph` (kNN + Euclidean MST), `minimum_spanning_tree_graph`, `self_tuning_graph`, and `graph_from_weights`. For held-out entry tuning on missing-data models, see `select_gamma`.

## Clustering paths & safe screening

`ConvexClusteringProblem` caches graph incidence, per-component centering, and sparse factorizations for warm-started paths. Use `iter_path` and `iter_path_summaries` to stream long paths in bounded memory, and `safe_screen_edges` to certify strictly unfused edges at the global optimum:

```python
from ssnalclust import (
    ConvexClusteringProblem,
    iter_path_summaries,
    k_neighbors_graph,
    safe_screen_edges,
)

W = k_neighbors_graph(X, n_neighbors=2, bandwidth="median")
problem = ConvexClusteringProblem(X, weights=W)

# Warm-started streaming path
for summary in iter_path_summaries(problem.iter_path([0.0, 0.2, 0.5, 1.0], store_history=False)):
    print(f"clusters={summary['n_clusters']}  gap={summary['relative_gap']:.2e}")

# Certified safe edge screening
result = problem.solve(gamma=0.2, tol=1e-8)
screen = safe_screen_edges(problem, result)
print(screen.summary())
```

## CLI & agent-native interface

`ssnalclust` ships a zero-dependency command-line interface and machine-readable discovery/serialization APIs suited for pipelines and automated agents:

```bash
# Discover models, solvers, certificates, and Lean 4 proofs
ssnalclust capabilities --json

# Fit from CSV, NPY, NPZ, or JSON with structured certificates and screening
ssnalclust fit data.csv --gamma 0.5 --bandwidth median --screen --json

# Stream a regularization path
ssnalclust path data.npy --gammas 0.1,0.5,1.0 --bandwidth median --json

# Inspect versions, solvers, and formal verification modules
ssnalclust doctor --json
```

In Python, inspect capabilities programmatically and serialize any result without flooding logs with raw arrays:

```python
from ssnalclust import describe_capabilities, list_solvers, solve

caps = describe_capabilities()
l1_solvers = list_solvers(model="complete", penalty="l1")

res = solve(X, gamma=0.5)
print(res.status_code)         # StatusCode.CONVERGED ('converged')
print(res.summary())           # Compact single-line diagnostic summary
payload = res.to_dict()        # Compact JSON-safe dict (shape/norm array descriptors)
json_str = res.to_json()       # Strict RFC 8259 JSON
```

For LLM and coding-agent entrypoints, see [AGENTS.md](AGENTS.md) and [llms.txt](llms.txt).

## Formal verification in Lean 4

The core mathematical guarantees underlying `ssnalclust` are machine-checked in Lean 4 + Mathlib under [`formal/`](formal/README.md) with **62 verified theorems and lemmas across 4 modules and 0 `sorry`s**:

- [`Moreau.lean`](formal/SsnalClustFormal/Moreau.lean) (23 theorems): $L_2$/$L_1$ Moreau decompositions, dual projection scale invariance, and KKT proximal equivalence.
- [`Duality.lean`](formal/SsnalClustFormal/Duality.lean) (11 theorems/lemmas): Graph adjoint identity $\langle BU, Z \rangle = \langle U, B^\top Z \rangle$, Fenchel slack identity, weak duality, strong convexity, `center_error_bound`, and `safe_edge_separation`.
- [`NewtonOperator.lean`](formal/SsnalClustFormal/NewtonOperator.lean) (10 theorems/lemmas): Clarke generalized Jacobian symmetry and $[0, I]$ Loewner bounds, SSNAL Hessian strict positive definiteness, and fused-Laplacian preconditioner dominance.
- [`MissingBox.lean`](formal/SsnalClustFormal/MissingBox.lean) (18 theorems): Observed-range box clipping non-increase for $L_1$/$L_2$/$L_\infty$ and exact boxed observed/unobserved dual slacks.

## Documentation

- [User guide](docs/user_guide.md) — scientific workflow, scaling, graph choice, paths, and model selection
- [Model definitions](docs/models.md) — complete, missing, generalized, feature-sparse, and biclustering formulations
- [API reference](docs/api.md) — public functions, estimators, and result classes
- [Method gallery](docs/gallery.md) — worked real-data examples across all model families
- [Newton operator](docs/newton_operator.md) — generalized Hessian derivation, sparse LU preconditioning, and numerical scaling
- [Estimator compatibility](docs/api_compatibility.md) — scikit-learn protocol conformance and transductive boundaries
- [Empirical studies & benchmarks](docs/index.md) — scalability, high-dimensional paths, streaming memory, recovery, and reference cross-checks

Build the HTML docs locally with `pip install '.[docs]'` and `python -m sphinx -b html -W --keep-going docs build/docs/html`.

## References

- Sun, Toh, and Yuan (2021), [Convex Clustering: Model, Theoretical Guarantee and Efficient Algorithm](https://www.jmlr.org/papers/volume22/18-694/18-694.pdf), *JMLR*.
- Chi, Molstad, Gao, and Chi (2025), [The Why and How of Convex Clustering](https://arxiv.org/html/2507.09077v2).
- Chi and Lange (2015), *Splitting Methods for Convex Clustering*, *JCGS*.
- Chambolle and Pock (2011), *A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging*, *JMIV*.

Citation metadata is provided in [CITATION.cff](CITATION.cff).
