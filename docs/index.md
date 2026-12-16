# ssnalclust — Convex clustering with certified solvers

`ssnalclust` solves convex clustering and structured fusion problems on sparse
graphs with primal-dual optimality certificates, scikit-learn estimators, safe
gap screening, a JSON CLI, and machine-checked Lean 4 proofs. All modern APIs
use `(n_samples, n_features)` layout (samples in rows).

## Quick start

```python
import numpy as np
from ssnalclust import ConvexClustering

X = np.array([[0.0, 0.0], [0.1, 0.2], [4.0, 4.0], [4.2, 4.1]])
fit = ConvexClustering(gamma=0.5, bandwidth="median").fit(X)
print(fit.labels_)
print(fit.result_.summary())
```

Start with [Installation](installation.md) and the [User guide](user_guide.md),
explore worked examples in the [Method gallery](gallery.md), or jump straight
to the [API reference](api.md).

## Formal verification in Lean 4

The core proximal, duality, semismooth Newton, and missing-data box theorems
underlying `ssnalclust` are verified in Lean 4 + Mathlib (`formal/SsnalClustFormal/`,
62 theorems and lemmas across 4 modules, 0 `sorry`s):

- `Moreau.lean` (23 theorems): $L_2$/$L_1$ Moreau decompositions, dual scale invariance, KKT equivalence.
- `Duality.lean` (11 theorems/lemmas): Graph adjoint identity, Fenchel slack, weak duality, `center_error_bound`, safe edge separation.
- `NewtonOperator.lean` (10 theorems/lemmas): Clarke Jacobian symmetry/bounds, SSNAL Hessian strict PD, fused-Laplacian preconditioner dominance.
- `MissingBox.lean` (18 theorems): Observed-range box clipping non-increase and exact boxed dual slacks.

See [formal/README.md](path:../formal/README.md) for the complete theorem-to-code map.

```{toctree}
:maxdepth: 1
:caption: Getting started & guides

Installation <installation>
User guide <user_guide>
Model definitions <models>
Real-data method gallery <gallery>
```

```{toctree}
:maxdepth: 1
:caption: API & architecture

API overview <api>
API docstrings <api_generated>
Estimator compatibility <api_compatibility>
Newton operator & preconditioning <newton_operator>
```

```{toctree}
:maxdepth: 1
:caption: Mathematical certificates

Algorithm derivation <algorithm_audit>
Missing-data certificates <missing_certificates>
Structured-model certificates <structured_certificates>
Generalized-loss certificates <generalized_certificates>
```

```{toctree}
:maxdepth: 1
:caption: Benchmarks & empirical studies

Scalability <scalability>
Newton performance <newton_performance>
High-dimensional paths <high_dimensional>
Streaming path memory <streaming_memory>
Streaming memory protocol <streaming_protocol>
Recovery study <recovery_study>
Optical Digits study <digits_study>
Optical Digits protocol <digits_protocol>
Optical Digits execution <digits_execution>
Wine held-out-entry study <wine_holdout>
Wine holdout protocol <heldout_protocol>
Corrected stability study <stability_study>
Corrected stability protocol <stability_protocol>
External comparison <external_reference>
Reference conventions <external_reference_conventions>
Other implementations <external_reference_candidates>
Baseline validation <validation>
Reliability validation <validation_followup>
Missing-data validation <validation_missing_and_recovery>
Project scope <scope>
Readiness ledger <readiness>
Release checklist <releasing>
Package installation checks <distribution_validation>
Platform validation <platform_validation>
```

The repository also includes [AGENTS.md](path:../AGENTS.md),
[llms.txt](path:../llms.txt), [contributing guidelines](path:../CONTRIBUTING.md),
[a changelog](path:../CHANGELOG.md), and [citation metadata](../CITATION.cff).
