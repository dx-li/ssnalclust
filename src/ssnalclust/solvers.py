"""Sparse convex clustering solvers with primal-dual certificates.

All public arrays use samples in rows. The incidence operator B has one row
per undirected edge. We minimize .5 sum_i m_i ||U_i-X_i||² + p(BU), with
p(V) = gamma sum_e w_e ||V_e||_q. The dual is
<X, B.T Z> - .5 sum_i ||(B.T Z)_i||²/m_i over dual norm balls.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu

from .prox import frobenius_norm, penalty_value, project_dual, prox_norm, row_norms
from .serialization import _StatusResultMixin


@dataclass(repr=False)
class SolverResult(_StatusResultMixin):
    """Solution and independently evaluated optimality diagnostics.

    ``gap`` is the absolute primal-dual gap; ``relative_gap`` divides by
    ``1 + abs(primal) + abs(dual)``. ``kkt_residual`` is the maximum normalized
    stationarity and proximal residual. Success requires both relative gap
    and KKT residual <= requested tolerance. ``history`` records each outer
    iteration (the initial point has iteration zero).
    """

    centers: np.ndarray
    dual: np.ndarray
    objective: float
    dual_objective: float
    gap: float
    relative_gap: float
    kkt_residual: float
    n_iter: int
    converged: bool
    history: list
    message: str
    strong_convexity: float = 1.0

    @property
    def center_error_bound(self):
        """Frobenius centroid error bound from strong convexity and the gap.

        In exact arithmetic ||U-U*||_F <= sqrt(2*gap/min(sample_weight)).
        This is a numerical evaluation of that bound, not interval arithmetic.
        A small relative gap can coexist with a large absolute error bound.
        """
        return float(np.sqrt(2.0) * np.sqrt(self.gap) / np.sqrt(self.strong_convexity))


def _positive(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")


def _diagnostics(x, u, z, b, radii, penalty, mass):
    # A feasible pair is essential: p(BU), never p(an unconverged split V).
    z = project_dual(z, radii, penalty)
    bt = b.T @ z
    differences = b @ u
    order = {"l1": 1, "l2": 2, "linf": np.inf}[penalty]
    edge_norms = row_norms(differences, ord=order)
    group_penalties = radii * edge_norms
    fusion = float(np.sum(group_penalties))
    primal = 0.5 * np.sum(mass * (u - x) ** 2) + fusion
    # Exact graph adjoint identity <X, B^T Z> = <B X, Z> avoids offset cancellation.
    dual = np.sum((b @ x) * z) - 0.5 * np.sum(bt**2 / mass)
    if not np.isfinite(primal) or not np.isfinite(dual):
        raise FloatingPointError("Objective overflowed; center or rescale X and weights")
    stationarity_vector = mass * (u - x) + bt
    # Fenchel gaps avoid cancellation between large primal/dual objectives.
    pairings = np.einsum("ij,ij->i", z, differences)
    if penalty == "l2":
        # Cancellation-free L2 Fenchel slack:
        # r*||d|| - <z, d> = (r - ||z||)*||d|| + 0.5*||z||*||d||*||d_hat - z_hat||^2
        # Preserves small angular slacks (theta^2 ~ 1e-19) lost in r*||d|| - <z, d>.
        z_norms = row_norms(z, ord=2)
        d_hat = np.zeros_like(differences)
        z_hat = np.zeros_like(z)
        np.divide(differences, edge_norms[:, None], out=d_hat, where=edge_norms[:, None] > 0)
        np.divide(z, z_norms[:, None], out=z_hat, where=z_norms[:, None] > 0)
        both_pos = (edge_norms > 0) & (z_norms > 0)
        angle_diff = np.where(both_pos[:, None], d_hat - z_hat, 0.0)
        angular = 0.5 * z_norms * edge_norms * np.einsum("ij,ij->i", angle_diff, angle_diff)
        radial = np.maximum(radii - z_norms, 0.0) * edge_norms
        slack = radial + angular
        if not np.isfinite(slack).all():
            raise FloatingPointError("Edge Fenchel gap overflowed; center or rescale X and weights")
    else:
        slack = group_penalties - pairings
        roundoff = 64 * np.finfo(float).eps * (group_penalties + np.abs(pairings))
        if not np.isfinite(slack).all() or np.any(slack < -roundoff):
            raise FloatingPointError("Negative edge Fenchel gap exceeds floating-point roundoff")
    scaled_stationarity = np.sqrt(mass) * (u - x) + bt / np.sqrt(mass)
    gap = float(0.5 * np.sum(scaled_stationarity**2) + np.maximum(slack, 0.0).sum())
    if not np.isfinite(gap):
        raise FloatingPointError("Duality gap overflowed; center or rescale X and weights")
    stationarity = frobenius_norm(stationarity_vector) / (
        1 + frobenius_norm(mass * (u - x)) + frobenius_norm(bt)
    )
    # Moreau-equivalent cancellation-free residual: d - prox(d + z) = proj(z + d) - z.
    residual = project_dual(z + differences, radii, penalty) - z
    subgradient = frobenius_norm(residual) / (
        1 + frobenius_norm(differences) + frobenius_norm(z)
    )
    return dict(
        objective=float(primal),
        dual_objective=float(dual),
        gap=gap,
        relative_gap=float(gap / (1 + abs(primal) + abs(dual))),
        kkt_residual=float(max(stationarity, subgradient)),
    )


def _reduced(x, u, z, b, radii, sigma, mass):
    q = b @ u + z / sigma
    v = prox_norm(q, radii / sigma)
    projected = project_dual(sigma * q, radii)
    value = (
        0.5 * np.sum(mass * (u - x) ** 2)
        + penalty_value(v, radii, "l2")
        + 0.5 * np.sum(projected**2) / sigma
        - 0.5 * np.sum(z**2) / sigma
    )
    grad = mass * (u - x) + b.T @ projected
    return float(value), grad


def _newton_operator(u, z, b, radii, sigma, mass):
    """Generalized Hessian M + sigma B.T J_projection B, matrix free."""
    q = sigma * (b @ u) + z
    if not np.isfinite(q).all():
        raise ValueError("Newton linearization overflow; rescale data or sigma")
    # Normalize before taking a norm: q may be finite even when squaring it
    # overflows or underflows. Compare the radius in the same scaled units.
    magnitude = np.max(np.abs(q), axis=1)
    unit = np.zeros_like(q)
    np.divide(q, magnitude[:, None], out=unit, where=magnitude[:, None] > 0)
    lengths = np.sqrt(np.einsum("ij,ij->i", unit, unit))
    scaled_radii = np.full_like(lengths, np.inf)
    with np.errstate(over="ignore"):
        np.divide(radii, magnitude, out=scaled_radii, where=magnitude > 0)
    outside = lengths > scaled_radii
    scale = np.ones_like(lengths)
    np.divide(scaled_radii, lengths, out=scale, where=outside)
    np.divide(unit, lengths[:, None], out=unit, where=lengths[:, None] > 0)
    # Zero interior directions makes the rank-one correction vanish there.
    # At positive-radius equality we retain the identity Jacobian selection.
    unit[~outside] = 0
    # A radius-zero ball is a constant map, even at its origin.
    scale[radii == 0] = 0

    def matvec(direction):
        direction = direction.reshape(u.shape)
        bd = b @ direction
        radial = np.einsum("ij,ij->i", unit, bd)
        transformed = bd - unit * radial[:, None]
        transformed *= scale[:, None]
        return (mass * direction + sigma * (b.T @ transformed)).ravel()

    operator = LinearOperator((u.size, u.size), matvec=matvec, dtype=float)
    fused = (~outside) & (radii > 0)
    preconditioner = None
    # For n >= 16 with active fused edges and sample-wise mass, factor the
    # scalar SPD fused-cluster Laplacian M + sigma * B_F^T B_F <= H(U).
    if (
        u.shape[0] >= 16
        and np.any(fused)
        and (np.ndim(mass) == 0 or (np.ndim(mass) == 2 and mass.shape == (u.shape[0], 1)))
    ):
        b_fused = b[fused]
        mass_vec = (
            np.full(u.shape[0], float(mass))
            if np.ndim(mass) == 0
            else np.asarray(mass, dtype=float).ravel()
        )
        l_fused = sparse.diags(mass_vec) + sigma * (b_fused.T @ b_fused)
        if np.isfinite(l_fused.data).all():
            try:
                lu = splu(l_fused.tocsc())

                def precond_matvec(v):
                    return lu.solve(v.reshape(u.shape)).ravel()

                preconditioner = LinearOperator(
                    operator.shape, matvec=precond_matvec, dtype=float
                )
            except (RuntimeError, MemoryError, ValueError):
                preconditioner = None
    if preconditioner is None:
        diagonal_edges = scale[:, None] * (1 - unit**2)
        diagonal = mass + sigma * (b.power(2).T @ diagonal_edges)
        preconditioner = LinearOperator(
            operator.shape, matvec=lambda v: v / diagonal.ravel(), dtype=float
        )
    return operator, preconditioner


def _ssn_step(x, u, z, b, radii, sigma, mass, target, inner_max_iter):
    for inner_iter in range(1, inner_max_iter + 1):
        value, grad = _reduced(x, u, z, b, radii, sigma, mass)
        norm = frobenius_norm(grad)
        if norm <= target:
            return u, True, inner_iter - 1
        hessian, preconditioner = _newton_operator(u, z, b, radii, sigma, mass)
        # Scale-invariant inexact semismooth Newton forcing: linear at large
        # gradients (0.01 * norm), superlinear near the root (norm**1.5),
        # bounded below by 1e-13 * norm to stay above float64 roundoff.
        cg_atol = max(min(0.01 * norm, norm**1.5), 1e-13 * norm)
        direction, info = cg(
            hessian,
            -grad.ravel(),
            M=preconditioner,
            rtol=0.0,
            atol=cg_atol,
            maxiter=max(50, min(u.size, 1000)),
        )
        direction = direction.reshape(u.shape)
        slope = np.sum(grad * direction)
        if info < 0 or not np.isfinite(direction).all() or slope >= 0:
            direction = -grad
            slope = -(norm**2)
        step = 1.0
        for _ in range(60):
            candidate = u + step * direction
            next_value, next_grad = _reduced(x, candidate, z, b, radii, sigma, mass)
            # At floating-point precision, accept only an improving residual.
            slack = 10 * np.finfo(float).eps * (1 + abs(value))
            if next_value <= value + 1e-4 * step * slope or (
                abs(next_value - value) <= slack and frobenius_norm(next_grad) < norm
            ):
                u = candidate
                break
            step *= 0.5
        else:
            return u, False, inner_iter
    return u, frobenius_norm(_reduced(x, u, z, b, radii, sigma, mass)[1]) <= target, inner_max_iter


def solve(
    X,
    weights=None,
    gamma=1.0,
    penalty="l2",
    solver="ssnal",
    tol=1e-6,
    max_iter=1000,
    *,
    sigma=1.0,
    inner_max_iter=100,
    x0=None,
    dual0=None,
    sample_weight=None,
    store_history=True,
    check_every=1,
):
    """Solve weighted sum-of-norms convex clustering.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real observations, with samples in rows.
    weights : dense or sparse matrix, optional
        Symmetric nonnegative adjacency, zero diagonal. None means a complete
        graph with unit weights. Prefer sparse weights for large problems.
    gamma : float, default=1
        Nonnegative fusion strength.
    penalty : {'l1', 'l2', 'linf'}, default='l2'
        Norm of each edge difference.
    solver : {'ssnal', 'admm', 'ama', 'fama'}, default='ssnal'
        SSNAL supports l2; the other methods support all three norms. FAMA is
        accelerated dual projected gradient (FISTA acceleration of AMA).
    tol : float, default=1e-6
        Required relative primal-dual gap and normalized KKT residual.
    max_iter : int, default=1000
        Maximum outer iterations. An unconverged result is returned on exhaustion.
    sigma : float, default=1
        Initial augmented-Lagrangian penalty for SSNAL; fixed ADMM penalty.
    inner_max_iter : int, default=100
        Maximum semismooth Newton iterations per SSNAL outer iteration.
    x0, dual0 : arrays, optional
        Warm starts in sample-row and edge-row layout, respectively. The dual
        start is projected onto the current feasible set.
    sample_weight : array of shape (n_samples,), optional
        Strictly positive fidelity weights; defaults to ones.
    store_history : bool, default=True
        Record every iteration. False returns an empty history and retains
        only the final diagnostics; useful for long streamed paths.
    check_every : int, default=1
        Evaluate convergence every this many iterations, and always on the
        final iterate. Values above one reduce certificate evaluation cost
        for first-order methods but can delay stopping. History contains only
        checked iterations. Every returned result is checked regardless.

    Returns
    -------
    SolverResult
        Centers, feasible dual variables, iteration history and certificates.
    """
    from .problem import ConvexClusteringProblem

    problem = ConvexClusteringProblem(X, weights, sample_weight)
    return problem.solve(
        gamma=gamma,
        penalty=penalty,
        solver=solver,
        tol=tol,
        max_iter=max_iter,
        sigma=sigma,
        inner_max_iter=inner_max_iter,
        x0=x0,
        dual0=dual0,
        store_history=store_history,
        check_every=check_every,
    )


def _solve_prepared(
    problem,
    gamma=1.0,
    penalty="l2",
    solver="ssnal",
    tol=1e-6,
    max_iter=1000,
    *,
    sigma=1.0,
    inner_max_iter=100,
    x0=None,
    dual0=None,
    store_history=True,
    check_every=1,
):
    x, original_x = problem._x, problem._original_x
    offset, mass = problem._offset, problem._mass
    b, edge_weights = problem._b, problem._edge_weights
    if not isinstance(store_history, (bool, np.bool_)):
        raise ValueError("store_history must be boolean")
    _positive(gamma, "gamma", allow_zero=True)
    _positive(tol, "tol")
    _positive(sigma, "sigma")
    for value, name in [
        (max_iter, "max_iter"),
        (inner_max_iter, "inner_max_iter"),
        (check_every, "check_every"),
    ]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if penalty not in ("l1", "l2", "linf"):
        raise ValueError("penalty must be 'l1', 'l2', or 'linf'")
    if solver not in ("ssnal", "admm", "ama", "fama"):
        raise ValueError("solver must be 'ssnal', 'admm', 'ama', or 'fama'")
    if solver == "ssnal" and penalty != "l2":
        raise ValueError("SSNAL supports penalty='l2'; use ADMM, AMA or FAMA for other norms")
    radii = gamma * edge_weights
    if not np.isfinite(radii).all():
        raise ValueError("gamma times weights must be finite")
    if np.iscomplexobj(x0) or np.iscomplexobj(dual0):
        raise ValueError("warm starts must be real")
    u = x.copy() if x0 is None else np.array(x0, dtype=float, copy=True) - offset
    z = (
        np.zeros((b.shape[0], x.shape[1]))
        if dual0 is None
        else np.array(dual0, dtype=float, copy=True)
    )
    if u.shape != x.shape or not np.isfinite(u).all():
        raise ValueError("x0 must be finite with the shape of X")
    if z.shape != (b.shape[0], x.shape[1]) or not np.isfinite(z).all():
        raise ValueError("dual0 must be finite with shape (n_edges, n_features)")
    z = project_dual(z, radii, penalty)
    if not np.any(radii):
        u, z = x.copy(), np.zeros_like(z)
    history = []
    status = _diagnostics(x, u, z, b, radii, penalty, mass)
    if store_history:
        history.append(dict(iteration=0, **status))
    if solver == "admm" and np.any(radii):
        linear_solve = problem._linear_solve(sigma)
        v = b @ u
    if solver in ("ama", "fama") and np.any(radii):
        # Gershgorin bound for ||B M^-1 B.T||; unweighted incidence.
        lipschitz = problem._lipschitz
        step_size = 1 / lipschitz
        extrapolated = z.copy()
        momentum = 1.0
    inner_ok = True
    stagnated = False
    stagnation_count = 0
    best_metric = max(status["relative_gap"], status["kkt_residual"])
    prev_primal_res = np.inf
    completed_iterations = 0
    for iteration in range(1, max_iter + 1):
        if max(status["relative_gap"], status["kkt_residual"]) <= tol:
            break
        if solver == "ssnal":
            # Inexact ALM: do not solve early subproblems to final accuracy.
            # The absolute cap is summable (paper criterion A'); the KKT-based
            # term tightens the solve as the current outer iterate improves.
            prev_u = u
            prev_z = z
            stationarity_scale = (
                1 + frobenius_norm(mass * (u - x)) + frobenius_norm(b.T @ z)
            )
            requested = 0.2 * max(status["kkt_residual"], tol) * stationarity_scale
            target = max(1e-13, min(0.1 / iteration**1.1, requested) / max(1.0, np.sqrt(sigma)))
            u, inner_ok, inner_iters = _ssn_step(
                x, u, z, b, radii, sigma, mass, target, inner_max_iter
            )
            bu = b @ u
            z = project_dual(z + sigma * bu, radii, penalty)
            primal_res = frobenius_norm(z - prev_z) / (sigma * (1.0 + frobenius_norm(bu)))
            # Adaptive sigma update tied to primal progress and inner convergence.
            if not inner_ok:
                sigma = max(sigma * 0.5, 1e-4)
            elif primal_res > 0.6 * prev_primal_res and inner_iters <= max(10, inner_max_iter // 2):
                sigma = min(sigma * 2.5, 1e6)
            elif inner_iters <= 3 and iteration % 2 == 0:
                sigma = min(sigma * 2.0, 1e6)
            prev_primal_res = primal_res
            # Stagnation guard: exit cleanly if SSNAL stops making progress.
            u_unchanged = np.allclose(
                u, prev_u, rtol=0.0, atol=1e-15 * (1.0 + float(np.max(np.abs(u))))
            )
            z_unchanged = np.allclose(
                z, prev_z, rtol=0.0, atol=1e-15 * (1.0 + float(np.max(np.abs(z), initial=0.0)))
            )
            no_move = u_unchanged and z_unchanged
        elif solver == "admm":
            u = linear_solve(mass * x + b.T @ (sigma * v - z))
            bu = b @ u
            # Over-relaxed ADMM (alpha = 1.6) accelerates convergence while
            # keeping z strictly dual-feasible at every iteration.
            bu_hat = 1.6 * bu - 0.6 * v
            v = prox_norm(bu_hat + z / sigma, radii / sigma, penalty)
            z = project_dual(z + sigma * bu_hat, radii, penalty)
            no_move = False
        else:
            old_z = z
            primal_at_extrapolation = x - (b.T @ extrapolated) / mass
            z = project_dual(
                extrapolated + step_size * (b @ primal_at_extrapolation), radii, penalty
            )
            u = x - (b.T @ z) / mass
            if solver == "fama":
                # O'Donoghue-Candes adaptive gradient restart on the dual.
                if np.sum((extrapolated - z) * (z - old_z)) > 0.0:
                    momentum = 1.0
                    extrapolated = z.copy()
                else:
                    next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
                    extrapolated = z + (momentum - 1) / next_momentum * (z - old_z)
                    momentum = next_momentum
            else:
                extrapolated = z
            no_move = False
        completed_iterations = iteration
        checked = iteration % check_every == 0 or iteration == max_iter
        if checked or (solver == "ssnal" and (no_move or not inner_ok)):
            status = _diagnostics(x, u, z, b, radii, penalty, mass)
            if checked and store_history:
                history.append(dict(iteration=iteration, **status))
            metric = max(status["relative_gap"], status["kkt_residual"])
            if solver == "ssnal":
                if metric < best_metric * (1.0 - 1e-6):
                    best_metric = metric
                    stagnation_count = 0
                elif no_move or not inner_ok:
                    stagnation_count += 1
                    if stagnation_count >= 3:
                        stagnated = True
                        if store_history and not checked:
                            history.append(dict(iteration=iteration, **status))
                        break
    solved_in_centered_coordinates = max(status["relative_gap"], status["kkt_residual"]) <= tol
    returned_centers = u + offset if np.any(radii) else original_x.copy()
    # Certificates must describe the actually returned, representable array.
    # Restoring a large offset may round away a small optimal displacement.
    status = _diagnostics(x, returned_centers - offset, z, b, radii, penalty, mass)
    if store_history:
        history[-1].update(status)
    converged = bool(max(status["relative_gap"], status["kkt_residual"]) <= tol)
    if converged:
        message = "Converged"
    elif stagnated:
        message = "Stopped due to stagnation; SSNAL made no further progress"
    else:
        message = "Maximum iterations reached"
    if solved_in_centered_coordinates and not converged:
        message = "Returned centers cannot meet tolerance at input scale; center or rescale X"
    if not converged and not inner_ok:
        message += "; final SSNAL inner solve did not meet its tolerance"
    return SolverResult(
        returned_centers,
        z,
        **status,
        n_iter=completed_iterations,
        converged=converged,
        history=history,
        message=message,
        strong_convexity=float(mass.min()),
    )
