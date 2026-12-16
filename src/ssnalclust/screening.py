"""Mathematically certified safe gap screening for convex clustering.

Every screening rule in this module is backed by strong convexity of the
squared-loss objective and weak duality:

    ||U - U*||_F <= R := sqrt(2 * gap / strong_convexity)

No heuristic thresholds are used; screened edges and features are certified
to hold at the exact global minimizer U* in exact arithmetic.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .prox import row_norms
from .serialization import _ResultMixin


@dataclass(repr=False)
class EdgeScreeningResult(_ResultMixin):
    """Safe edge-separation screening certificate for squared-loss clustering.

    For any edge e = (i, j) with ``strictly_unfused_mask[e] == True``,
    ``||(B U)_e||_2 > sqrt(2) * radius`` guarantees ``U*_i != U*_j`` at the
    exact global optimum.
    """

    strictly_unfused_mask: np.ndarray
    radius: float
    edge_threshold: float
    edge_norms: np.ndarray
    n_edges: int
    n_screened_unfused: int
    screened_fraction: float


@dataclass(repr=False)
class FeatureScreeningResult(_ResultMixin):
    """Safe feature screening certificate for feature-sparse convex clustering.

    ``strictly_zero_mask[j] == True`` certifies ``U*[:, j] == 0`` at the exact
    global optimum. ``strictly_nonzero_mask[j] == True`` certifies
    ``U*[:, j] != 0`` via ``||U[:, j]||_2 > radius``.
    ``feature_norm_upper_bounds[j]`` bounds ``||U*[:, j]||_2`` from above.
    """

    strictly_zero_mask: np.ndarray
    strictly_nonzero_mask: np.ndarray
    radius: float
    feature_norms: np.ndarray
    centered_data_norms: np.ndarray
    feature_norm_upper_bounds: np.ndarray
    n_features: int
    n_screened_zero: int
    n_screened_nonzero: int
    screened_zero_fraction: float


def safe_screen_edges(problem, result):
    """Identify edges proven strictly unfused (U*_i != U*_j) at the global optimum.

    Uses the strong-convexity gap ball ``||U - U*||_F <= R = sqrt(2 * gap / mu)``
    together with the edgewise Cauchy-Schwarz inequality
    ``||(U_i - U_j) - (U*_i - U*_j)||_2 <= sqrt(2) * R``.

    Parameters
    ----------
    problem : ConvexClusteringProblem
        Prepared clustering problem supplying the incidence operator B.
    result : SolverResult
        Primal-dual solve result for ``problem`` (need not have converged to
        machine precision; any valid primal-dual gap yields a sound test).

    Returns
    -------
    EdgeScreeningResult
        Boolean mask of strictly unfused edges, safe radius, and summary stats.
    """
    if not hasattr(problem, "_b") or not hasattr(problem, "n_samples"):
        raise ValueError("problem must be a ConvexClusteringProblem instance")
    if not hasattr(result, "centers") or not hasattr(result, "gap"):
        raise ValueError("result must be a SolverResult with centers and gap")
    centers = np.asarray(result.centers, dtype=float)
    if centers.shape != (problem.n_samples, problem.n_features) or not np.isfinite(centers).all():
        raise ValueError("result.centers must be finite and match problem shape")
    gap = float(result.gap)
    strong_convexity = float(getattr(result, "strong_convexity", 1.0))
    if not np.isfinite(gap) or gap < 0.0:
        raise ValueError("result.gap must be finite and nonnegative")
    if not np.isfinite(strong_convexity) or strong_convexity <= 0.0:
        raise ValueError("result.strong_convexity must be finite and positive")

    radius = float(np.sqrt(2.0) * np.sqrt(gap) / np.sqrt(strong_convexity))
    edge_threshold = float(np.sqrt(2.0) * radius)
    differences = problem._b @ centers
    edge_norms = row_norms(differences, ord=2)
    mask = edge_norms > edge_threshold
    n_edges = int(problem.n_edges)
    n_screened = int(np.count_nonzero(mask))
    fraction = float(n_screened / n_edges) if n_edges > 0 else 0.0
    return EdgeScreeningResult(
        strictly_unfused_mask=mask,
        radius=radius,
        edge_threshold=edge_threshold,
        edge_norms=edge_norms,
        n_edges=n_edges,
        n_screened_unfused=n_screened,
        screened_fraction=fraction,
    )


def safe_screen_features(X, result, feature_weights=None, alpha=1.0):
    """Identify features certified strictly zero or strictly nonzero in ``solve_sparse``.

    Let ``C = X - mean(X, axis=0)`` and ``r_j = alpha * feature_weights[j]``.
    Because scaling any feature column toward zero never increases the row
    fusion penalty ``sum_e w_e ||(B U)_e||_2``, any feature satisfying
    ``||C[:, j]||_2 < r_j`` (or ``||C[:, j]||_2 == 0``) is guaranteed to satisfy
    ``U*[:, j] == 0`` at the exact global minimizer for every fusion strength
    ``gamma >= 0`` and graph ``B``. When ``n_features == 1`` or the graph has
    no edges, the dynamic dual-ball rule ``||Z_feat[j]||_2 + R < r_j`` is also
    provably sound and is included. Conversely, ``||U[:, j]||_2 > R`` certifies
    ``U*[:, j] != 0``.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real data matrix passed to :func:`solve_sparse`.
    result : StructuredResult
        Result returned by :func:`solve_sparse`.
    feature_weights : array-like of shape (n_features,), optional
        Nonnegative feature penalty weights; defaults to ones.
    alpha : float, default=1.0
        Nonnegative feature sparsity strength.

    Returns
    -------
    FeatureScreeningResult
        Certified zero/nonzero masks, norm upper bounds, and summary stats.
    """
    if np.iscomplexobj(X):
        raise ValueError("X must be real")
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 1 or not np.isfinite(arr).all():
        raise ValueError("X must be a nonempty finite 2D array")
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, Real)
        or not np.isfinite(alpha)
        or alpha < 0.0
    ):
        raise ValueError("alpha must be finite and nonnegative")
    if feature_weights is None:
        fw = np.ones(arr.shape[1], dtype=float)
    else:
        if np.iscomplexobj(feature_weights):
            raise ValueError("feature_weights must be real")
        fw = np.asarray(feature_weights, dtype=float)
        if fw.shape != (arr.shape[1],) or not np.isfinite(fw).all() or (fw < 0.0).any():
            raise ValueError("feature_weights must have one finite nonnegative value per feature")
    with np.errstate(over="ignore"):
        radii = float(alpha) * fw
    if not np.isfinite(radii).all():
        raise ValueError("alpha times feature_weights must be finite")

    if not hasattr(result, "centers") or not hasattr(result, "gap"):
        raise ValueError("result must be a StructuredResult with centers and gap")
    centers = np.asarray(result.centers, dtype=float)
    if centers.shape != arr.shape or not np.isfinite(centers).all():
        raise ValueError("result.centers must be finite and match X shape")
    gap = float(result.gap)
    if not np.isfinite(gap) or gap < 0.0:
        raise ValueError("result.gap must be finite and nonnegative")

    centered = arr - arr.mean(axis=0)
    if not np.isfinite(centered).all():
        raise ValueError("Centering overflowed; rescale X")

    radius = float(np.sqrt(2.0 * gap))
    centered_data_norms = row_norms(centered.T, ord=2)
    feature_norms = row_norms(centers.T, ord=2)

    # Exact static screening: valid for all gamma >= 0, graphs B, and dimensions d >= 1.
    strictly_zero = (centered_data_norms == 0.0) | (centered_data_norms < radii)

    duals = getattr(result, "duals", None) or {}
    feat_dual = duals.get("feature")
    row_dual = duals.get("row")
    feat_dual_norms = None
    if feat_dual is not None:
        feat_dual_arr = np.asarray(feat_dual, dtype=float)
        if feat_dual_arr.shape == (arr.shape[1], arr.shape[0]):
            feat_dual_norms = row_norms(feat_dual_arr, ord=2)
            # Dynamic dual-ball zero screening is unconditionally sound when
            # d == 1 or when no graph fusion edges are present.
            edgeless = row_dual is not None and np.asarray(row_dual).shape[0] == 0
            if arr.shape[1] == 1 or edgeless:
                strictly_zero = strictly_zero | (feat_dual_norms + radius < radii)

    strictly_nonzero = feature_norms > radius
    upper_bounds = np.where(strictly_zero, 0.0, feature_norms + radius)
    if feat_dual_norms is not None:
        # Fenchel slack identity: (r_j - ||Z_feat_j||_2) * ||U*[:, j]||_2 <= gap.
        margin = radii - feat_dual_norms
        tight = (~strictly_zero) & (margin > 0.0)
        upper_bounds = np.where(tight, np.minimum(upper_bounds, gap / np.where(tight, margin, 1.0)), upper_bounds)

    n_features = int(arr.shape[1])
    n_zero = int(np.count_nonzero(strictly_zero))
    n_nonzero = int(np.count_nonzero(strictly_nonzero))
    return FeatureScreeningResult(
        strictly_zero_mask=strictly_zero,
        strictly_nonzero_mask=strictly_nonzero,
        radius=radius,
        feature_norms=feature_norms,
        centered_data_norms=centered_data_norms,
        feature_norm_upper_bounds=upper_bounds,
        n_features=n_features,
        n_screened_zero=n_zero,
        n_screened_nonzero=n_nonzero,
        screened_zero_fraction=float(n_zero / n_features),
    )
