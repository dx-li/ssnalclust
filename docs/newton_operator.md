# Newton operator: algebra, preconditioning, and numerical scaling

SSNAL applies preconditioned conjugate gradients (PCG) to a generalized Hessian
of the reduced augmented-Lagrangian objective. The operator remains matrix free:

```text
H[D] = M*D + sigma * B.T @ J[B@D].
```

Here `B` is the oriented incidence matrix, `M` contains positive fidelity
masses, and `J` is block diagonal over edges. Each block is a Clarke
generalized Jacobian of projection onto the Euclidean ball of radius
`r = gamma * w`, evaluated at `q = sigma * (B@U) + Z`.

For a positive radius, the selected block is the identity when `||q|| <= r`.
Outside the ball it is `(r / ||q||) * (I - e * e.T)`, where `e = q / ||q||`.
At positive radius equality the implementation retains the identity selection.
A zero-radius ball is a constant map, so its block is zero even at the origin.
These choices preserve symmetry and positive semidefiniteness (`0 <= J <= I`);
positive fidelity masses make `H` strictly positive definite. See the
[algorithm derivation](algorithm_audit.md) for the role of the interior
identity contribution.

## Equivalent matrix-free application

Set `e = 0` and `a = 1` on interior (fused) edges. On exterior edges use the
unit normal `e` and `a = r / ||q||`. Override `a = 0` for zero-radius edges.
Every block then shares the single expression:

```text
J[v] = a * (v - e * dot(e, v)).
```

This allows a single rowwise inner product (`np.einsum`) and full-array
operations per CG step, eliminating repeated boolean gathers and scatters over
exterior edges without assembling a dense Hessian.

## Fused-Laplacian sparse LU preconditioning

For large penalty parameters `sigma`, interior edges (`||q|| <= r`) contribute
exact scalar Laplacian blocks `sigma * B_fused.T @ B_fused` across all features.
When enough edges are fused, `_newton_operator` factors the scalar matrix:

```text
P = diag(M) + sigma * (B_fused.T @ B_fused)
```

once per Newton step using sparse LU (`scipy.sparse.linalg.splu`) and applies
it to all feature columns simultaneously. Because `0 <= J_ext <= I` on exterior
edges, `P` satisfies the exact Loewner bound `P <= H`, making it a well-conditioned
symmetric positive-definite preconditioner. When no edges are fused (or for
problem sizes where diagonal scaling suffices), the solver falls back to the
exact diagonal Jacobi preconditioner:

```text
diag(H) = M + sigma * (B**2).T @ (a * (1 - e**2)),
```

where `B**2` denotes entrywise squaring (valid for arbitrary incidence entries).

## Overflow- and underflow-safe normalization

Squaring finite `q` entries directly can overflow at large magnitudes or
underflow at tiny ones, leading to the wrong projection branch or Jacobian.
The linearization instead normalizes each row by its infinity norm first:

```text
m = max(abs(q))
s = q / m
length = sqrt(dot(s, s))
scaled_radius = r / m
```

For nonzero `q`, `length` remains in `[1, sqrt(n_features)]`. Comparing
`length > scaled_radius`, computing the exterior factor as
`scaled_radius / length`, and normalizing `s` by `length` avoids ever forming
`m * length`. An overflowing `r / m` represents an interior edge via an
infinite scaled radius; zero vectors receive an explicit interior selection
followed by the zero-radius override. If forming `q` itself overflows, the
operator raises a rescaling error.

## Formal verification and testing

The algebraic properties of the Newton operator are machine-checked in Lean 4
in [`formal/SsnalClustFormal/NewtonOperator.lean`](../formal/SsnalClustFormal/NewtonOperator.lean):

- `clarkeProjL2_symm`: symmetry of each Clarke Jacobian block
- `clarkeProjL2_quad_nonneg` and `clarkeProjL2_quad_le_norm_sq`: `0 <= J <= I` Loewner bounds
- `ssnalHessianQuad_bounds` and `ssnalHessianQuad_pos`: strict positive definiteness of `H`
- `fused_laplacian_preconditioner_dominance`: `M + sigma * L_fused <= H`

In Python, `tests/test_newton_operator.py` independently assembles dense
edge-block Hessians on small graphs to verify action, symmetry, positive
definiteness, Jacobi and fused-Laplacian preconditioners, finite differences
of the reduced gradient, scale invariance under `1e-200` and `1e200`, and
explicit `maxfloat` and subnormal boundary blocks. See
[measured Newton performance](newton_performance.md) for benchmark timings.
