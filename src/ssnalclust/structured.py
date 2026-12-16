"""Convex biclustering and feature-sparse convex clustering via PDHG.

The primal-dual hybrid gradient method uses exact proximal updates and a
conservative operator norm bound. Its stopping test requires both a feasible
primal-dual gap and KKT conditions on the returned primal and dual arrays.
"""

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy import sparse

from .graph import graph_from_weights
from .prox import frobenius_norm, project_dual, row_norms
from .serialization import _StatusResultMixin


@dataclass(repr=False)
class StructuredResult(_StatusResultMixin):
    """Solution, feasible dual variables, and measured KKT diagnostics.

    ``duals`` maps penalty names to arrays with groups in rows: ``row`` has
    shape (n_row_edges, n_features), ``column`` has shape (n_column_edges,
    n_samples), and ``feature`` has shape (n_features, n_samples). Only the
    penalties belonging to the requested model appear. ``dual_objective`` is
    a feasible dual lower bound, ``gap`` is the absolute primal-dual gap,
    and ``relative_gap`` divides it by ``1 + abs(objective) + abs(dual_objective)``.
    Convergence requires both ``relative_gap <= tol`` and
    ``kkt_residual <= tol``. The gap is evaluated by a nonnegative residual
    decomposition to avoid subtracting nearly equal objective values.

    For sparse clustering, ``centers`` are on centered data, ``offset`` is the
    removed feature mean, and ``feature_norms`` contains the column norms of
    these centers. ``centers + offset`` restores the original coordinates.
    For biclustering, ``offset`` and ``feature_norms`` are None.
    """

    centers: np.ndarray
    objective: float
    kkt_residual: float
    n_iter: int
    converged: bool
    history: list
    duals: dict
    offset: np.ndarray | None = None
    feature_norms: np.ndarray | None = None
    # Appended defaults preserve the existing positional construction API.
    dual_objective: float = float("nan")
    gap: float = float("nan")
    relative_gap: float = float("nan")

    @property
    def center_error_bound(self):
        """Frobenius centroid error bound from 1-strong convexity and the gap.

        In exact arithmetic ||U - U*||_F <= sqrt(2 * gap).
        """
        if not np.isfinite(self.gap):
            return float("nan")
        return float(np.sqrt(2.0 * max(self.gap, 0.0)))


def _data(X):
    if sparse.issparse(X) or np.iscomplexobj(X):
        raise ValueError("X must be a real, finite dense two-dimensional array")
    try:
        X = np.array(X, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a numeric two-dimensional array") from exc
    if X.ndim != 2 or min(X.shape) < 1 or not np.isfinite(X).all():
        raise ValueError("X must be a nonempty finite two-dimensional array")
    return X


def _scalar(value, name, positive=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        adjective = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {adjective}")


def _radii(strength, weights, name):
    _scalar(strength, name)
    with np.errstate(over="ignore"):
        radii = strength * weights
    if not np.isfinite(radii).all():
        raise ValueError(f"{name} times weights must be finite")
    return radii


@dataclass
class _Term:
    name: str
    radii: np.ndarray
    forward: Callable[[np.ndarray], np.ndarray]
    adjoint: Callable[[np.ndarray], np.ndarray]
    norm_bound_squared: float


def _graph_term(name, B, radii, transpose=False):
    # ||B||^2 = lambda_max(B.T B) <= 2 * maximum vertex degree.
    bound = 2 * float(np.max(np.asarray(B.power(2).sum(axis=0))))
    if transpose:
        return _Term(name, radii, lambda u: B @ u.T, lambda z: (B.T @ z).T, bound)
    return _Term(name, radii, lambda u: B @ u, lambda z: B.T @ z, bound)


def _diagnostics(X, U, duals, terms):
    adjoint = np.zeros_like(U)
    objective = 0.5 * np.sum((U - X) ** 2)
    dual_linear = 0.0
    fenchel_gap = 0.0
    residual = 0.0
    for term in terms:
        Z = duals[term.name]
        differences = term.forward(U)
        norm_Z = row_norms(Z, ord=2)
        feasibility_slack = 32 * np.finfo(float).eps * term.radii
        if np.any(norm_Z > term.radii + feasibility_slack):
            raise ValueError("Structured dual variables are outside their feasible norm balls")
        adjoint += term.adjoint(Z)
        group_penalties = term.radii * row_norms(differences, ord=2)
        pairings = np.einsum("ij,ij->i", Z, differences)
        slacks = group_penalties - pairings
        # Feasibility makes each Fenchel slack nonnegative. Only cancellation
        # at the scale of its own two terms may be rounded down to zero.
        roundoff = 64 * np.finfo(float).eps * (group_penalties + np.abs(pairings))
        if np.any(slacks < -roundoff):
            raise ValueError("Negative structured Fenchel gap exceeds floating-point roundoff")
        objective += np.sum(group_penalties)
        fenchel_gap += np.sum(np.maximum(slacks, 0.0))
        # <X,K*Z> = <KX,Z> avoids multiplying a large common data offset by
        # adjoint entries whose sum only cancels after rounding.
        dual_linear += np.einsum("ij,ij->", term.forward(X), Z)
        proximal_residual = Z - project_dual(Z + differences, term.radii)
        residual = max(
            residual,
            frobenius_norm(proximal_residual)
            / (1 + frobenius_norm(differences) + frobenius_norm(Z)),
        )
    stationarity_vector = U - X + adjoint
    stationarity = frobenius_norm(stationarity_vector) / (
        1 + frobenius_norm(U - X) + frobenius_norm(adjoint)
    )
    gap = 0.5 * np.sum(stationarity_vector**2) + fenchel_gap
    dual_objective = dual_linear - 0.5 * np.sum(adjoint**2)
    status = dict(
        objective=float(objective),
        dual_objective=float(dual_objective),
        gap=float(gap),
        relative_gap=float(gap / (1 + abs(objective) + abs(dual_objective))),
        kkt_residual=float(max(stationarity, residual)),
    )
    if not all(np.isfinite(value) for value in status.values()):
        raise ValueError("Numerical overflow in structured solve; rescale X and weights")
    return status


def _pdhg(X, terms, tol, max_iter, x0=None, dual0=None, store_history=True, check_every=1):
    _scalar(tol, "tol", positive=True)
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
    if x0 is not None:
        if np.iscomplexobj(x0):
            raise ValueError("x0 must be real")
        U = np.array(x0, dtype=float, copy=True)
        if U.shape != X.shape or not np.isfinite(U).all():
            raise ValueError("x0 must be finite with the shape of X")
    else:
        U = X.copy()
    extrapolated = U.copy()
    duals = {}
    if dual0 is not None and not isinstance(dual0, dict):
        raise ValueError("dual0 must be a dictionary mapping penalty names to dual arrays")
    for term in terms:
        expected_shape = term.forward(U).shape
        if dual0 is not None and term.name in dual0:
            raw_z = dual0[term.name]
            if np.iscomplexobj(raw_z):
                raise ValueError(f"dual0['{term.name}'] must be real")
            Z = np.array(raw_z, dtype=float, copy=True)
            if Z.shape != expected_shape or not np.isfinite(Z).all():
                raise ValueError(
                    f"dual0['{term.name}'] must be finite with shape {expected_shape}"
                )
            duals[term.name] = project_dual(Z, term.radii)
        else:
            duals[term.name] = np.zeros(expected_shape, dtype=float)
    active = [term for term in terms if np.any(term.radii)]
    status = _diagnostics(X, U, duals, terms)
    history = [dict(iteration=0, **status)] if store_history else []
    bound = sum(term.norm_bound_squared for term in active)
    # Chambolle-Pock Algorithm 2 with residual-balanced step adaptation,
    # exploiting 1-strong convexity of 0.5 ||U-X||_F^2 while keeping
    # tau_k * sigma_k = 0.99^2 / bound invariant and bounding total variation.
    tau = 0.99 / np.sqrt(bound) if bound else 1.0
    sigma = tau
    rebalance_weight = 1.0
    completed_iterations = 0
    for iteration in range(1, max_iter + 1):
        if max(status["kkt_residual"], status["relative_gap"]) <= tol:
            break
        adjoint = np.zeros_like(U)
        d_res_terms = 0.0
        for term in active:
            old_z = duals[term.name]
            Z = project_dual(old_z + sigma * term.forward(extrapolated), term.radii)
            duals[term.name] = Z
            adjoint += term.adjoint(Z)
            d_res_terms = float(np.hypot(d_res_terms, frobenius_norm(Z - old_z)))
        previous = U
        # prox_{tau f}(V), f(U) = 0.5 ||U-X||_F^2.
        U = (U - tau * adjoint + tau * X) / (1.0 + tau)
        du = U - previous
        p_res = frobenius_norm(du) / tau
        d_res = d_res_terms / sigma
        theta = 1.0 / np.sqrt(1.0 + 2.0 * tau)
        if p_res < 0.5 * d_res and sigma / tau < 1e4:
            tau *= theta
            sigma /= theta
            extrapolated = U + theta * du
        elif d_res < 0.5 * p_res and tau / sigma < 1e4 and rebalance_weight > 1e-4:
            inv_step = 1.0 + rebalance_weight * (1.0 / theta - 1.0)
            tau *= inv_step
            sigma /= inv_step
            rebalance_weight *= 0.95
            extrapolated = U + theta * du
        else:
            extrapolated = 2.0 * U - previous
        completed_iterations = iteration
        if iteration % check_every == 0 or iteration == max_iter:
            status = _diagnostics(X, U, duals, terms)
            if store_history:
                history.append(dict(iteration=iteration, **status))
    return StructuredResult(
        centers=U,
        **status,
        n_iter=completed_iterations,
        converged=max(status["kkt_residual"], status["relative_gap"]) <= tol,
        history=history,
        duals=duals,
    )


def solve_biclustering(
    X,
    row_weights=None,
    column_weights=None,
    gamma_row=1.0,
    gamma_col=1.0,
    tol=1e-6,
    max_iter=10000,
    *,
    x0=None,
    dual0=None,
    store_history=True,
    check_every=1,
):
    r"""Solve convex row-and-column fusion without centering the input.

    Minimize over U with shape (n_samples, n_features)::

        0.5 * ||U-X||_F^2
        + gamma_row * sum_e row_weights[e] * ||(B_row U)[e, :]||_2
        + gamma_col * sum_e column_weights[e] * ||(U B_col.T)[:, e]||_2

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite dense data.
    row_weights, column_weights : array-like or sparse matrices, optional
        Symmetric, nonnegative adjacency with zero diagonal on samples and
        features respectively. None selects a complete graph with unit weights.
    gamma_row, gamma_col : float, default=1
        Finite nonnegative row and column fusion strengths.
    tol : float, default=1e-6
        Maximum relative primal-dual gap and normalized KKT residual.
    max_iter : int, default=10000
        Maximum PDHG iterations. Check ``result.converged`` after solving.
    x0 : array-like, optional
        Warm-start centroids of shape (n_samples, n_features).
    dual0 : dict, optional
        Warm-start dual dictionary mapping ``'row'`` and/or ``'column'`` to arrays.
    store_history : bool, default=True
        Record checked iterations in ``result.history``.
    check_every : int, default=1
        Evaluate convergence diagnostics every this many iterations.

    Returns
    -------
    StructuredResult
        Centers in input coordinates, primal/dual objectives, gap, KKT and duals.
    """
    X = _data(X)
    Br, wr = graph_from_weights(row_weights, X.shape[0])
    Bc, wc = graph_from_weights(column_weights, X.shape[1])
    terms = [
        _graph_term("row", Br, _radii(gamma_row, wr, "gamma_row")),
        _graph_term("column", Bc, _radii(gamma_col, wc, "gamma_col"), transpose=True),
    ]
    return _pdhg(
        X,
        terms,
        tol,
        max_iter,
        x0=x0,
        dual0=dual0,
        store_history=store_history,
        check_every=check_every,
    )


def solve_sparse(
    X,
    weights=None,
    gamma=1.0,
    alpha=1.0,
    feature_weights=None,
    tol=1e-6,
    max_iter=10000,
    *,
    x0=None,
    dual0=None,
    store_history=True,
    check_every=1,
):
    r"""Solve feature-sparse convex clustering after centering each feature.

    Let ``offset = mean(X, axis=0)`` and ``C = X - offset``. Minimize::

        0.5 * ||U-C||_F^2
        + gamma * sum_e weights[e] * ||(B U)[e, :]||_2
        + alpha * sum_j feature_weights[j] * ||U[:, j]||_2

    The feature penalty can shrink whole centered columns to zero. Returned
    centers are U, not U + offset; feature norms must be interpreted in those
    centered coordinates. This is explicitly an objective on centered data.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite dense observations; features are centered internally.
    weights : array-like or sparse matrix, optional
        Symmetric nonnegative sample adjacency, zero diagonal. None selects
        the complete graph with unit weights.
    gamma, alpha : float, default=1
        Finite nonnegative fusion and feature sparsity strengths respectively.
    feature_weights : array-like of shape (n_features,), optional
        Finite nonnegative feature penalties, defaulting to ones.
    tol : float, default=1e-6
        Maximum relative primal-dual gap and normalized KKT residual.
    max_iter : int, default=10000
        Maximum PDHG iterations. Check ``result.converged`` after solving.
    x0 : array-like, optional
        Warm-start centered centroids of shape (n_samples, n_features).
    dual0 : dict, optional
        Warm-start dual dictionary mapping ``'row'`` and/or ``'feature'`` to arrays.
    store_history : bool, default=True
        Record checked iterations in ``result.history``.
    check_every : int, default=1
        Evaluate convergence diagnostics every this many iterations.

    Returns
    -------
    StructuredResult
        Centered centers, column ``feature_norms``, removed ``offset``, and
        diagnostics for the objective on centered data.
    """
    X = _data(X)
    with np.errstate(over="ignore", invalid="ignore"):
        offset = X.mean(axis=0)
        X -= offset
    if not np.isfinite(X).all():
        raise ValueError("Centering overflowed; rescale X")
    B, weights = graph_from_weights(weights, X.shape[0])
    if feature_weights is None:
        feature_weights = np.ones(X.shape[1])
    if np.iscomplexobj(feature_weights):
        raise ValueError("feature_weights must be real")
    feature_weights = np.asarray(feature_weights, dtype=float)
    if (
        feature_weights.shape != (X.shape[1],)
        or not np.isfinite(feature_weights).all()
        or (feature_weights < 0).any()
    ):
        raise ValueError("feature_weights must have one finite nonnegative value per feature")
    terms = [
        _graph_term("row", B, _radii(gamma, weights, "gamma")),
        _Term(
            "feature", _radii(alpha, feature_weights, "alpha"), lambda u: u.T, lambda z: z.T, 1.0
        ),
    ]
    result = _pdhg(
        X,
        terms,
        tol,
        max_iter,
        x0=x0,
        dual0=dual0,
        store_history=store_history,
        check_every=check_every,
    )
    result.offset = offset
    result.feature_norms = row_norms(result.centers.T, ord=2)
    return result
