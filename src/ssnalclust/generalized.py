"""Convex clustering with Huber, Bernoulli, and Poisson fidelity.

The primal-dual hybrid gradient algorithm follows Chambolle and Pock (2011),
https://doi.org/10.1007/s10851-010-0251-1. Each fidelity
proximal step is solved directly; no quadratic-loss dual gap is reused.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.special import kl_div, xlogy

from .graph import graph_from_weights
from .prox import frobenius_norm, penalty_value, project_dual, prox_norm, row_norms
from .serialization import _StatusResultMixin


@dataclass(repr=False)
class GeneralizedResult(_StatusResultMixin):
    """Natural parameters with loss-specific primal-dual and KKT certificates.

    ``centers`` and ``fitted_means`` coincide for Huber. For logistic and
    Poisson loss, fitted means are sigmoid(centers) and exp(centers).
    ``dual`` is feasible for both the edge balls and fidelity conjugate.
    ``dual_scale`` records global shrinkage of the internal PDHG multiplier
    to obtain that certificate. A zero scale gives a valid but often weak
    lower bound. Convergence requires both relative gap and KKT <= tol.
    """

    centers: np.ndarray
    fitted_means: np.ndarray
    objective: float
    kkt_residual: float
    n_iter: int
    converged: bool
    history: list
    dual: np.ndarray
    dual_objective: float = float("nan")
    gap: float = float("nan")
    relative_gap: float = float("nan")
    dual_scale: float = float("nan")


def _sigmoid_pair(u):
    """Success and failure probabilities, preserving representable tails."""
    exponential = np.exp(-np.abs(u))
    small = exponential / (1 + exponential)
    large = 1 / (1 + exponential)
    return np.where(u >= 0, large, small), np.where(u >= 0, small, large)


def _fidelity(u, x, loss, delta):
    if loss == "huber":
        residual = u - x
        absolute = np.abs(residual)
        quadratic = np.minimum(absolute, delta)
        value = np.sum(0.5 * quadratic**2 + delta * (absolute - quadratic))
        gradient = np.clip(residual, -delta, delta)
        means = u.copy()
    elif loss == "logistic":
        # This avoids cancellation in log(1+exp(u))-x*u for binary x.
        value = np.sum(
            np.logaddexp(0.0, -np.abs(u)) + (1 - x) * np.maximum(u, 0.0) + x * np.maximum(-u, 0.0)
        )
        means, failures = _sigmoid_pair(u)
        # Keep the small failure probability when sigmoid(u) rounds to one.
        gradient = np.where(u >= 0, (1 - x) - failures, means - x)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            means = np.exp(u)
            value = np.sum(means - x * u)
        gradient = means - x
    return float(value), gradient, means


def _repair_boundary_edges(x, b, edge_feasible, divergence, loss):
    """Locally damp offending incident edges at boundary nodes (x==0 or x==1)."""
    viol_pos = (x == 0.0) & (divergence > 0.0)
    viol_neg = (x == 1.0) & (divergence < 0.0) if loss == "logistic" else np.zeros_like(viol_pos)
    if not (np.any(viol_pos) or np.any(viol_neg)):
        return edge_feasible, divergence
    repaired = edge_feasible.copy()
    b_csc = b.tocsc()
    indptr, indices, data = b_csc.indptr, b_csc.indices, b_csc.data
    for _ in range(2):
        changed = False
        rows_pos, cols_pos = np.nonzero(viol_pos)
        for i, j in zip(rows_pos, cols_pos):
            start, end = indptr[i], indptr[i + 1]
            if start == end:
                continue
            edges = indices[start:end]
            signs = data[start:end]
            contrib = signs * repaired[edges, j]
            pos_mask = contrib > 0.0
            if np.any(pos_mask):
                pos_sum = float(np.sum(contrib[pos_mask]))
                excess = float(divergence[i, j])
                if excess >= pos_sum:
                    repaired[edges[pos_mask], j] = 0.0
                else:
                    factor = max(0.0, float(np.nextafter(1.0 - excess / pos_sum, 0.0)))
                    repaired[edges[pos_mask], j] *= factor
                changed = True
        rows_neg, cols_neg = np.nonzero(viol_neg)
        for i, j in zip(rows_neg, cols_neg):
            start, end = indptr[i], indptr[i + 1]
            if start == end:
                continue
            edges = indices[start:end]
            signs = data[start:end]
            contrib = signs * repaired[edges, j]
            neg_mask = contrib < 0.0
            if np.any(neg_mask):
                neg_sum = float(np.sum(-contrib[neg_mask]))
                excess = float(-divergence[i, j])
                if excess >= neg_sum:
                    repaired[edges[neg_mask], j] = 0.0
                else:
                    factor = max(0.0, float(np.nextafter(1.0 - excess / neg_sum, 0.0)))
                    repaired[edges[neg_mask], j] *= factor
                changed = True
        if not changed:
            break
        divergence = b.T @ repaired
        viol_pos = (x == 0.0) & (divergence > 0.0)
        viol_neg = (
            (x == 1.0) & (divergence < 0.0) if loss == "logistic" else np.zeros_like(viol_pos)
        )
        if not (np.any(viol_pos) or np.any(viol_neg)):
            break
    return repaired, divergence


def _certificate_dual(x, b, dual, radii, loss, delta, penalty):
    """Repair the fidelity-conjugate domain via local boundary repair and global shrinkage."""
    edge_feasible = project_dual(dual, radii, penalty)
    had_nonzero = bool(np.any(edge_feasible != 0.0))
    divergence = b.T @ edge_feasible
    if loss in ("logistic", "poisson"):
        edge_feasible, divergence = _repair_boundary_edges(
            x, b, edge_feasible, divergence, loss
        )
        if had_nonzero and not np.any(edge_feasible != 0.0):
            return np.zeros_like(edge_feasible), np.zeros_like(x), 0.0
    scale = 1.0
    if loss == "huber":
        maximum = np.max(np.abs(divergence), initial=0.0)
        if maximum > delta:
            scale = delta / maximum
    else:
        positive = divergence > 0
        if np.any(positive):
            with np.errstate(over="ignore"):
                scale = min(scale, float(np.min(x[positive] / divergence[positive])))
        if loss == "logistic":
            negative = divergence < 0
            if np.any(negative):
                with np.errstate(over="ignore"):
                    scale = min(scale, float(np.min((1 - x[negative]) / -divergence[negative])))
    if scale < 1:
        scale = float(np.nextafter(scale, 0.0))

    def in_domain(a):
        if loss == "huber":
            return np.all(np.abs(a) <= delta)
        if loss == "logistic":
            # Comparing divergence directly catches violations that would
            # disappear if computing x-a rounded back onto 0 or 1.
            return np.all((a <= x) & (a >= x - 1))
        return np.all(a <= x)

    # Recompute from the actual arrays to check rounding of graph reductions.
    # Boundary wrong signs may survive every positive rescaling: zero is a
    # valid fallback, not a reason to pretend an infeasible bound is finite.
    for _ in range(5):
        candidate = scale * edge_feasible
        divergence = b.T @ candidate
        if in_domain(divergence):
            return candidate, divergence, scale
        scale = float(np.nextafter(0.99 * scale, 0.0))
    return np.zeros_like(edge_feasible), np.zeros_like(x), 0.0


def _log_mean_kl(q, mean, log_mean):
    """KL(q,exp(log_mean)), retaining finite values after exp underflow."""
    # A caller's sigmoid may underflow before exp(log_mean) does. Recover
    # any still-representable mean before using the true-underflow formula.
    mean = np.array(mean, copy=True)
    zero_mean = mean == 0
    mean[zero_mean] = np.exp(log_mean[zero_mean])
    values = kl_div(q, mean)
    # Some special-function implementations evaluate KL as three large
    # cancelling terms near q=mean. Use its convergent local series instead:
    # KL = mean * sum_{k>=2} (-1)^k t^k/[k(k-1)], t=(q-mean)/mean.
    close = (mean > 0) & (np.abs(q - mean) <= 0.001 * mean)
    t = (q[close] - mean[close]) / mean[close]
    polynomial = np.full_like(t, 1 / 56)
    for coefficient in (-1 / 42, 1 / 30, -1 / 20, 1 / 12, -1 / 6, 0.5):
        polynomial = coefficient + t * polynomial
    values[close] = mean[close] * t**2 * polynomial
    underflow = (mean == 0) & (q > 0)
    if np.any(underflow):
        values[underflow] = q[underflow] * (np.log(q[underflow]) - log_mean[underflow] - 1)
    return values


def _generalized_diagnostics(x, u, dual, b, radii, loss, delta, penalty):
    value, gradient, means = _fidelity(u, x, loss, delta)
    feasible, divergence, scale = _certificate_dual(x, b, dual, radii, loss, delta, penalty)
    differences = b @ u
    order = {"l1": 1, "l2": 2, "linf": np.inf}[penalty]
    group_penalties = radii * row_norms(differences, ord=order)
    pairings = np.einsum("ij,ij->i", feasible, differences)
    slacks = group_penalties - pairings
    roundoff = 64 * np.finfo(float).eps * (group_penalties + np.abs(pairings))
    if np.any(slacks < -roundoff):
        raise FloatingPointError("Negative edge Fenchel gap exceeds floating-point roundoff")
    if loss == "huber":
        residual = u - x
        clipped = np.clip(residual, -delta, delta)
        data_gaps = 0.5 * (clipped + divergence) ** 2 + np.maximum(
            np.abs(residual) - delta, 0.0
        ) * (delta + np.sign(residual) * divergence)
        # Apply the graph adjoint identity before multiplying large offsets.
        dual_objective = np.einsum("ij,ij->", b @ x, feasible) - 0.5 * np.sum(divergence**2)
    elif loss == "logistic":
        q = x - divergence
        dual_objective = -np.sum(xlogy(q, q) + xlogy(1 - q, 1 - q))
        _, failures = _sigmoid_pair(u)
        data_gaps = _log_mean_kl(q, means, -np.logaddexp(0.0, -u)) + _log_mean_kl(
            1 - q, failures, -np.logaddexp(0.0, u)
        )
    else:
        q = x - divergence
        dual_objective = np.sum(q - xlogy(q, q))
        data_gaps = _log_mean_kl(q, means, u)
    gap = float(np.sum(data_gaps) + np.sum(np.maximum(slacks, 0.0)))
    objective = float(value + np.sum(group_penalties))
    stationarity = frobenius_norm(gradient + divergence) / (
        1 + frobenius_norm(gradient) + frobenius_norm(divergence)
    )
    # Moreau-equivalent cancellation-free residual: d - prox(d + z) = proj(z + d) - z.
    edge_residual = project_dual(feasible + differences, radii, penalty) - feasible
    edge_error = frobenius_norm(edge_residual) / (
        1 + frobenius_norm(differences) + frobenius_norm(feasible)
    )
    status = dict(
        objective=objective,
        dual_objective=float(dual_objective),
        gap=gap,
        relative_gap=float(gap / (1 + abs(objective) + abs(dual_objective))),
        kkt_residual=float(max(stationarity, edge_error)),
        dual_scale=scale,
    )
    if not all(np.isfinite(number) for number in status.values()) or gap < 0:
        raise FloatingPointError("Objective or certificate overflowed; rescale X")
    return status, feasible, means


def _prox_fidelity(y, x, step, loss, delta):
    """Separable fidelity prox, with safeguarded monotone scalar roots."""
    if loss == "huber":
        residual = y - x
        return y - step * np.clip(residual / (1 + step), -delta, delta)
    if loss == "logistic":
        low = y - step * (1 - x)
        high = y + step * x
    else:
        # The root lies between y and the unpenalized optimum log(x).
        # At x=0 there is no finite unpenalized optimum; expand a lower
        # bracket instead. These brackets change no model parameters.
        logs = np.zeros_like(x)
        np.log(x, out=logs, where=x > 0)
        low = np.where(x > 0, np.minimum(y, logs), y - 1.0)
        high = np.where(x > 0, np.maximum(y, logs), y)
        # If the root is positive, exp(root) <= x + max(y,0)/step.
        # Form that upper bound in log space even when y itself is huge.
        log_x = np.where(x > 0, logs, -np.inf)
        log_y = np.full_like(y, -np.inf)
        np.log(y, out=log_y, where=y > 0)
        positive_bound = np.maximum(0.0, np.logaddexp(log_x, log_y - np.log(step)))
        high = np.minimum(high, positive_bound)
        low = np.minimum(low, high - 1.0)
        for _ in range(64):
            with np.errstate(over="ignore"):
                below = low - y + step * (np.exp(low) - x) > 0
            if not np.any(below):
                break
            low[below] -= np.maximum(1.0, high[below] - low[below])
        else:
            raise FloatingPointError("Could not bracket Poisson proximal root; rescale X")
    current = np.minimum(np.maximum(y, low), high)
    for _ in range(100):
        if loss == "logistic":
            means, failures = _sigmoid_pair(current)
            gradient = np.where(current >= 0, (1 - x) - failures, means - x)
            derivative = 1 + step * means * failures
        else:
            with np.errstate(over="ignore"):
                means = np.exp(current)
            gradient = means - x
            derivative = 1 + step * means
        residual = current - y + step * gradient
        with np.errstate(invalid="ignore", divide="ignore"):
            correction = residual / derivative
        # An exponential's absolute evaluation error grows with its value.
        # Requiring only a fixed absolute equation residual can therefore
        # reject an already machine-accurate root for large counts. Accept
        # a Newton correction below a few ulps of the natural parameter.
        # The outer KKT check remains unchanged and may still report that
        # the requested global accuracy is unattainable at this data scale.
        accurate = (np.abs(residual) <= 2e-13 * (1 + np.abs(current) + np.abs(y))) | (
            np.isfinite(correction)
            & (np.abs(correction) <= 4 * np.finfo(float).eps * (1 + np.abs(current)))
        )
        if np.all(accurate):
            return current
        high = np.where(residual > 0, current, high)
        low = np.where(residual < 0, current, low)
        with np.errstate(invalid="ignore", divide="ignore"):
            newton = current - correction
        midpoint = low + 0.5 * (high - low)
        margin = 0.01 * (high - low)
        valid = np.isfinite(newton) & (newton > low + margin) & (newton < high - margin)
        next_value = np.where(valid, newton, midpoint)
        # Roots already accurate should not be displaced by bracket logic.
        current = np.where(accurate, current, next_value)
    raise FloatingPointError("Fidelity proximal root did not converge; rescale X")


def _initial_centers(x, b, radii, loss):
    if loss == "huber":
        return x.copy()
    active = b[radii > 0]
    count, labels = connected_components(active.T @ active, directed=False)
    # Accumulate by component in one pass; scanning labels separately for
    # every component becomes quadratic when many vertices are isolated.
    log_sums = np.full((count, x.shape[1]), -np.inf)
    with np.errstate(divide="ignore"):
        np.logaddexp.at(log_sums, labels, np.log(x))
    if loss == "logistic":
        log_failure_sums = np.full_like(log_sums, -np.inf)
        with np.errstate(divide="ignore"):
            np.logaddexp.at(log_failure_sums, labels, np.log1p(-x))
        if np.any(np.isneginf(log_sums) | np.isneginf(log_failure_sums)):
            raise ValueError(
                "logistic loss has no finite optimum: a connected "
                "component has an all-zero or all-one feature"
            )
        # The component-size factors cancel. Computing the two log sums
        # separately retains failure probabilities when mean(x) rounds to1.
        component_centers = log_sums - log_failure_sums
    else:
        if np.any(np.isneginf(log_sums)):
            raise ValueError(
                "poisson loss has no finite optimum: a connected component has an all-zero feature"
            )
        component_centers = log_sums - np.log(np.bincount(labels))[:, None]
    return component_centers[labels]


def _generalized_reduced(x, u, z, b, radii, sigma, loss, delta):
    """Evaluate generalized augmented Lagrangian and gradient with V eliminated."""
    fid_val, fid_grad, _ = _fidelity(u, x, loss, delta)
    if not np.isfinite(fid_val) or not np.isfinite(fid_grad).all():
        return np.inf, fid_grad
    q = b @ u + z / sigma
    if not np.isfinite(q).all():
        return np.inf, fid_grad
    v = prox_norm(q, radii / sigma, "l2")
    projected = project_dual(sigma * q, radii, "l2")
    value = (
        fid_val
        + penalty_value(v, radii, "l2")
        + 0.5 * np.sum(projected**2) / sigma
        - 0.5 * np.sum(z**2) / sigma
    )
    grad = fid_grad + b.T @ projected
    return float(value), grad


def _generalized_hessian(u, x, z, b, radii, sigma, loss, delta, grad_norm):
    """Generalized Hessian diag(f''(U)) + sigma B.T J_projection B with preconditioner."""
    if loss == "huber":
        damp = max(1e-8 * min(1.0, grad_norm), 1e-12)
        h_diag = np.where(np.abs(u - x) <= delta, 1.0, damp)
    elif loss == "logistic":
        means, failures = _sigmoid_pair(u)
        h_diag = np.maximum(means * failures, 1e-12)
    else:
        with np.errstate(over="ignore"):
            h_diag = np.clip(np.exp(u), 1e-12, 1e150)

    q = sigma * (b @ u) + z
    if not np.isfinite(q).all():
        raise ValueError("Newton linearization overflow; rescale data or sigma")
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
    unit[~outside] = 0
    scale[radii == 0] = 0

    def matvec(direction):
        direction = direction.reshape(u.shape)
        bd = b @ direction
        radial = np.einsum("ij,ij->i", unit, bd)
        transformed = bd - unit * radial[:, None]
        transformed *= scale[:, None]
        return (h_diag * direction + sigma * (b.T @ transformed)).ravel()

    operator = LinearOperator((u.size, u.size), matvec=matvec, dtype=float)
    fused = (~outside) & (radii > 0)
    preconditioner = None
    n, d = u.shape
    if n >= 16 and np.any(fused):
        b_fused = b[fused]
        lap = sigma * (b_fused.T @ b_fused)
        if np.isfinite(lap.data).all():
            try:
                if d <= 8:
                    factors = [
                        splu((sparse.diags(h_diag[:, j]) + lap).tocsc()) for j in range(d)
                    ]

                    def precond_col(v):
                        mat = v.reshape(n, d)
                        out = np.empty_like(mat)
                        for j, lu in enumerate(factors):
                            out[:, j] = lu.solve(mat[:, j])
                        return out.ravel()

                    preconditioner = LinearOperator(
                        operator.shape, matvec=precond_col, dtype=float
                    )
                else:
                    h_row = np.maximum(np.mean(h_diag, axis=1), 1e-12)
                    lu = splu((sparse.diags(h_row) + lap).tocsc())

                    def precond_avg(v):
                        return lu.solve(v.reshape(n, d)).ravel()

                    preconditioner = LinearOperator(
                        operator.shape, matvec=precond_avg, dtype=float
                    )
            except (RuntimeError, MemoryError, ValueError):
                preconditioner = None
    if preconditioner is None:
        diagonal_edges = scale[:, None] * (1 - unit**2)
        diagonal = h_diag + sigma * (b.power(2).T @ diagonal_edges)
        preconditioner = LinearOperator(
            operator.shape, matvec=lambda v: v / diagonal.ravel(), dtype=float
        )
    return operator, preconditioner


def _generalized_ssn_step(x, u, z, b, radii, sigma, loss, delta, target, inner_max_iter):
    for inner_iter in range(1, inner_max_iter + 1):
        value, grad = _generalized_reduced(x, u, z, b, radii, sigma, loss, delta)
        norm = frobenius_norm(grad)
        if norm <= target:
            return u, True, inner_iter - 1
        hessian, preconditioner = _generalized_hessian(
            u, x, z, b, radii, sigma, loss, delta, norm
        )
        cg_atol = max(min(0.05 * norm, norm**1.5), 1e-13 * norm)
        direction, info = cg(
            hessian,
            -grad.ravel(),
            M=preconditioner,
            rtol=0.0,
            atol=cg_atol,
            maxiter=max(50, min(u.size, 1000)),
        )
        direction = direction.reshape(u.shape)
        slope = float(np.sum(grad * direction))
        if info < 0 or not np.isfinite(direction).all() or slope >= 0:
            direction = -grad
            slope = -(norm**2)
        max_d = float(np.max(np.abs(direction)))
        step = min(1.0, 50.0 / max_d) if (loss == "poisson" and max_d > 50.0) else 1.0
        for _ in range(60):
            candidate = u + step * direction
            next_value, next_grad = _generalized_reduced(
                x, candidate, z, b, radii, sigma, loss, delta
            )
            if np.isfinite(next_value) and np.isfinite(next_grad).all():
                slack = 10 * np.finfo(float).eps * (1 + abs(value))
                if next_value <= value + 1e-4 * step * slope or (
                    abs(next_value - value) <= slack and frobenius_norm(next_grad) < norm
                ):
                    u = candidate
                    break
            step *= 0.5
        else:
            return u, False, inner_iter
    _, final_grad = _generalized_reduced(x, u, z, b, radii, sigma, loss, delta)
    return u, frobenius_norm(final_grad) <= target, inner_max_iter


def solve_generalized(
    X,
    weights=None,
    gamma=1.0,
    loss="huber",
    huber_delta=1.0,
    penalty="l2",
    tol=1e-6,
    max_iter=10000,
    *,
    solver="auto",
    x0=None,
    dual0=None,
    store_history=True,
    check_every=1,
):
    """Minimize separable convex fidelity plus weighted centroid fusion.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Huber accepts real finite data. Logistic accepts values in [0, 1]
        (binary observations or Bernoulli proportions); Poisson accepts
        nonnegative counts, including noninteger nonnegative observations.
    weights : symmetric nonnegative adjacency matrix, optional
        Dense or sparse; zero diagonal. None means complete unit graph.
    gamma : float, default=1
        Nonnegative fusion strength applied to natural parameters.
    loss : {'huber', 'logistic', 'poisson'}, default='huber'
        Elementwise fidelity: Huber_delta(U-X), log(1+exp(U))-X*U,
        or exp(U)-X*U. Huber is .5*r**2 inside delta and
        delta*abs(r)-.5*delta**2 outside. Poisson omits log-factorial constants.
    huber_delta : float, default=1
        Strictly positive Huber transition threshold.
    penalty : {'l1', 'l2', 'linf'}, default='l2'
        Norm of each edge's natural-parameter difference.
    tol : float, default=1e-6
        Required relative primal-dual gap and normalized KKT residual.
    max_iter : int, default=10000
        Maximum outer iterations; exhaustion returns converged=False.
    solver : {'auto', 'ssnal', 'pdhg'}, default='auto'
        Optimization algorithm. ``'auto'`` selects semismooth Newton ALM
        (``'ssnal'``) for ``penalty='l2'`` and diagonally preconditioned PDHG
        (``'pdhg'``) for ``'l1'`` and ``'linf'``.
    x0 : array-like, optional
        Warm-start natural parameters of shape (n_samples, n_features).
    dual0 : array-like, optional
        Warm-start edge duals of shape (n_edges, n_features).
    store_history : bool, default=True
        Record checked iterations in ``result.history``.
    check_every : int, default=1
        Evaluate convergence diagnostics every this many iterations.

    Notes
    -----
    These losses are not globally strongly convex; Huber solutions can be
    nonunique. Logistic and Poisson have finite unique natural-parameter
    solutions under the validated component conditions. A component whose
    feature is entirely Bernoulli zero/one or Poisson zero has an unattained
    likelihood infimum and is rejected. At gamma=0 each vertex is a component,
    so boundary observations are rejected, rather than clipped to manufacture
    a finite estimate. Weights remain fixed throughout optimization.

    For ``penalty='l2'``, ``solver='ssnal'`` uses the exact diagonal fidelity
    Hessian with fused-Laplacian preconditioning. ``solver='pdhg'`` uses
    diagonally preconditioned Pock-Chambolle steps satisfying
    ``||Sigma^{1/2} B T^{1/2}||_2 < 1``. Edge multipliers are repaired to
    satisfy the fidelity-conjugate domain before certification.
    """
    if np.iscomplexobj(X):
        raise ValueError("X must be real")
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("X must be a nonempty finite 2D array")
    for value, name, zero_allowed in [
        (gamma, "gamma", True),
        (tol, "tol", False),
        (huber_delta, "huber_delta", False),
    ]:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value < 0
            or (value == 0 and not zero_allowed)
        ):
            raise ValueError(
                f"{name} must be finite and {'nonnegative' if zero_allowed else 'positive'}"
            )
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not isinstance(store_history, (bool, np.bool_)):
        raise ValueError("store_history must be boolean")
    if (
        isinstance(check_every, (bool, np.bool_))
        or not isinstance(check_every, Integral)
        or check_every < 1
    ):
        raise ValueError("check_every must be a positive integer")
    if loss not in ("huber", "logistic", "poisson"):
        raise ValueError("loss must be 'huber', 'logistic', or 'poisson'")
    if penalty not in ("l1", "l2", "linf"):
        raise ValueError("penalty must be 'l1', 'l2', or 'linf'")
    if solver not in ("auto", "ssnal", "pdhg"):
        raise ValueError("solver must be 'auto', 'ssnal', or 'pdhg'")
    chosen_solver = ("ssnal" if penalty == "l2" else "pdhg") if solver == "auto" else solver
    if chosen_solver == "ssnal" and penalty != "l2":
        raise ValueError("SSNAL supports penalty='l2'; use solver='pdhg' for other norms")
    if loss == "logistic" and np.any((x < 0) | (x > 1)):
        raise ValueError("logistic observations must lie in [0, 1]")
    if loss == "poisson" and np.any(x < 0):
        raise ValueError("poisson observations must be nonnegative")
    b, edge_weights = graph_from_weights(weights, len(x))
    with np.errstate(over="ignore"):
        radii = gamma * edge_weights
    if not np.isfinite(radii).all():
        raise ValueError("gamma times weights must be finite")
    # Always validate component identifiability via _initial_centers.
    default_u = _initial_centers(x, b, radii, loss)
    if x0 is not None:
        if np.iscomplexobj(x0):
            raise ValueError("x0 must be real")
        u = np.array(x0, dtype=float, copy=True)
        if u.shape != x.shape or not np.isfinite(u).all():
            raise ValueError("x0 must be finite with the shape of X")
    else:
        u = default_u
    if dual0 is not None:
        if np.iscomplexobj(dual0):
            raise ValueError("dual0 must be real")
        dual = np.array(dual0, dtype=float, copy=True)
        if dual.shape != (b.shape[0], x.shape[1]) or not np.isfinite(dual).all():
            raise ValueError("dual0 must be finite with shape (n_edges, n_features)")
        dual = project_dual(dual, radii, penalty)
    else:
        dual = np.zeros((b.shape[0], x.shape[1]))

    status, feasible, means = _generalized_diagnostics(
        x, u, dual, b, radii, loss, huber_delta, penalty
    )
    history = [dict(iteration=0, **status)] if store_history else []
    converged = max(status["relative_gap"], status["kkt_residual"]) <= tol
    completed_iterations = 0

    if not converged and chosen_solver == "ssnal":
        sigma = 1.0
        inner_max_iter = 60
        best_metric = max(status["relative_gap"], status["kkt_residual"])
        stagnation_count = 0
        prev_primal_res = np.inf
        for iteration in range(1, max_iter + 1):
            prev_u = u
            prev_dual = dual
            _, fid_grad, _ = _fidelity(u, x, loss, huber_delta)
            stat_scale = 1.0 + frobenius_norm(fid_grad) + frobenius_norm(b.T @ dual)
            requested = 0.2 * max(status["kkt_residual"], tol) * stat_scale
            target = max(1e-13, min(0.1 / iteration**1.1, requested) / max(1.0, np.sqrt(sigma)))
            u, inner_ok, inner_iters = _generalized_ssn_step(
                x, u, dual, b, radii, sigma, loss, huber_delta, target, inner_max_iter
            )
            bu = b @ u
            dual = project_dual(dual + sigma * bu, radii, "l2")
            primal_res = frobenius_norm(dual - prev_dual) / (sigma * (1.0 + frobenius_norm(bu)))
            if not inner_ok:
                sigma = max(sigma * 0.5, 1e-4)
            elif primal_res > 0.6 * prev_primal_res and inner_iters <= max(10, inner_max_iter // 2):
                sigma = min(sigma * 2.5, 1e6)
            elif inner_iters <= 3 and iteration % 2 == 0:
                sigma = min(sigma * 2.0, 1e6)
            prev_primal_res = primal_res
            completed_iterations = iteration
            no_move = np.allclose(
                u, prev_u, rtol=0.0, atol=1e-15 * (1.0 + float(np.max(np.abs(u))))
            ) and np.allclose(
                dual, prev_dual, rtol=0.0, atol=1e-15 * (1.0 + float(np.max(np.abs(dual), initial=0.0)))
            )
            checked = iteration % check_every == 0 or iteration == max_iter
            if checked or no_move or not inner_ok:
                status, feasible, means = _generalized_diagnostics(
                    x, u, dual, b, radii, loss, huber_delta, penalty
                )
                if checked and store_history:
                    history.append(dict(iteration=iteration, **status))
                metric = max(status["relative_gap"], status["kkt_residual"])
                converged = metric <= tol
                if converged:
                    if store_history and not checked:
                        history.append(dict(iteration=iteration, **status))
                    break
                if metric < best_metric * (1.0 - 1e-6):
                    best_metric = metric
                    stagnation_count = 0
                elif no_move or not inner_ok:
                    stagnation_count += 1
                    if stagnation_count >= 3:
                        if store_history and not checked:
                            history.append(dict(iteration=iteration, **status))
                        break
    elif not converged:
        extrapolated = u.copy()
        degree = np.asarray(b.power(2).sum(axis=0)).ravel()
        # Diagonal Pock-Chambolle preconditioning: ||Sigma^{1/2} B T^{1/2}||_2 <= 0.99 < 1.
        pos_degree = degree[degree > 0]
        d_ref = float(np.median(pos_degree)) if len(pos_degree) else 1.0
        scale = np.sqrt(0.5 * d_ref)
        tau = ((0.99 * scale) / np.maximum(degree, 1.0))[:, None]
        sigma = 0.99 / (2.0 * scale)
        for iteration in range(1, max_iter + 1):
            dual = project_dual(dual + sigma * (b @ extrapolated), radii, penalty)
            next_u = _prox_fidelity(u - tau * (b.T @ dual), x, tau, loss, huber_delta)
            extrapolated = 2 * next_u - u
            u = next_u
            completed_iterations = iteration
            if iteration % check_every == 0 or iteration == max_iter:
                status, feasible, means = _generalized_diagnostics(
                    x, u, dual, b, radii, loss, huber_delta, penalty
                )
                if store_history:
                    history.append(dict(iteration=iteration, **status))
                converged = max(status["relative_gap"], status["kkt_residual"]) <= tol
                if converged:
                    break

    return GeneralizedResult(
        centers=u,
        fitted_means=means,
        **status,
        n_iter=completed_iterations,
        converged=converged,
        history=history,
        dual=feasible,
    )
