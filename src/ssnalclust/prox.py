"""Row-wise norm proximal maps and projections onto their dual balls."""

import numpy as np


def row_norms(values, ord=2):
    """Compute overflow- and underflow-safe row norms for ord in {1, 2, inf}."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("values must be 2D")
    if values.shape[0] == 0 or values.shape[1] == 0:
        return np.zeros(values.shape[0], dtype=float)
    if ord == np.inf:
        return np.max(np.abs(values), axis=1)
    if ord == 1:
        return np.sum(np.abs(values), axis=1)
    if ord == 2:
        scale = np.max(np.abs(values), axis=1)
        scaled = np.zeros_like(values)
        np.divide(values, scale[:, None], out=scaled, where=scale[:, None] > 0)
        return scale * np.sqrt(np.einsum("ij,ij->i", scaled, scaled))
    raise ValueError("ord must be 1, 2, or np.inf")


def frobenius_norm(values):
    """Compute overflow- and underflow-safe Frobenius norm."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    scaled = arr / scale
    return float(scale * np.sqrt(np.sum(scaled * scaled)))


def _project_l1_ball(values, radii):
    """Vectorized cancellation-free water-filling projection onto L1 balls."""
    result = values.copy()
    with np.errstate(over="ignore"):
        outside = np.sum(np.abs(values), axis=1) > radii
    v = np.abs(values[outside])
    if len(v):
        ordered = np.sort(v, axis=1)[:, ::-1]
        n_rows, n_cols = ordered.shape
        r = radii[outside]
        # Cumulative water-filling cost to drop the top k coordinates down to
        # ordered[:, k]. Using adjacent differences avoids cancelling huge
        # nearly-equal coordinates against a small radius.
        cum_cost = np.zeros((n_rows, n_cols), dtype=float)
        if n_cols > 1:
            diffs = ordered[:, :-1] - ordered[:, 1:]
            k = np.arange(1, n_cols, dtype=float)
            with np.errstate(over="ignore"):
                np.cumsum(diffs * k, axis=1, out=cum_cost[:, 1:])
        active = np.maximum(1, np.sum(cum_cost < r[:, None], axis=1))
        rows = np.arange(n_rows)
        level = ordered[rows, active - 1]
        budget = r - cum_cost[rows, active - 1]
        above = v >= level[:, None]
        projected = np.where(above, v - level[:, None] + (budget / active)[:, None], 0.0)
        result[outside] = np.sign(values[outside]) * projected
    return result


def project_dual(values, radii, penalty="l2"):
    """Project rows onto balls dual to ``penalty`` with given radii.

    The projection radius does not depend on a proximal step size: the
    conjugate of a weighted norm is an indicator function.
    """
    values = np.asarray(values, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if values.ndim != 2 or radii.shape != (values.shape[0],):
        raise ValueError("values must be 2D and radii must have one entry per row")
    if not np.isfinite(values).all() or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("values and radii must be finite; radii must be nonnegative")
    if penalty == "l1":
        return np.clip(values, -radii[:, None], radii[:, None])
    if penalty == "l2":
        # Normalize before computing the norm: both squared norms and the
        # true norm may exceed float64, and radius/norm can underflow.
        maximum = np.max(np.abs(values), axis=1, initial=0.0)
        scaled = np.zeros_like(values)
        np.divide(values, maximum[:, None], out=scaled, where=maximum[:, None] > 0)
        norms = np.linalg.norm(scaled, axis=1)
        threshold = np.full_like(norms, np.inf)
        np.divide(radii, norms, out=threshold, where=norms > 0)
        outside = maximum > threshold
        result = values.copy()
        result[outside] = scaled[outside] / norms[outside, None] * radii[outside, None]
        return result
    if penalty == "linf":
        return _project_l1_ball(values, radii)
    raise ValueError("penalty must be 'l1', 'l2', or 'linf'")


def prox_norm(values, radii, penalty="l2"):
    """Proximal map of the sum of row norms, via Moreau decomposition."""
    return np.asarray(values) - project_dual(values, radii, penalty)


def penalty_value(values, radii, penalty):
    """Evaluate a weighted sum of row norms."""
    order = {"l1": 1, "l2": 2, "linf": np.inf}[penalty]
    return float(radii @ row_norms(values, ord=order))
