"""Connected and locally scaled similarity graphs for convex clustering."""

from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from .graph import _knn_query, _resolve_median_bandwidth, _scale_for_knn
from .prox import row_norms


def _data(X):
    if sparse.issparse(X):
        raise ValueError("X must be a finite real dense array")
    try:
        values = np.asarray(X)
        if np.iscomplexobj(values):
            raise ValueError("X must be real")
        values = values.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a finite real dense array") from exc
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("X must have finite nonempty shape (n_samples, n_features)")
    return values


def _bandwidth(bandwidth):
    if bandwidth == "median":
        return
    if (
        isinstance(bandwidth, (bool, np.bool_))
        or not isinstance(bandwidth, Real)
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise ValueError("bandwidth must be finite and positive, or 'median'")


def _neighbors(value, name, n_samples):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return min(value, n_samples - 1)


def minimum_spanning_tree_graph(X, bandwidth=1.0):
    """Gaussian-weighted exact Euclidean minimum spanning tree.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real observations.
    bandwidth : float or {'median'}, default=1.0
        Edge weights are exp(-distance**2 / (2 * bandwidth**2)). ``'median'``
        uses the median MST edge length.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (n_samples, n_samples)
        Symmetric adjacency with exactly n_samples - 1 undirected edges.
        A singleton returns an empty (1, 1) adjacency.

    Notes
    -----
    Uses a dense Euclidean distance matrix and ``scipy.sparse.csgraph.minimum_spanning_tree``:
    O(n_samples²) memory and O(n_samples² * n_features) distance work. It is
    intended for moderate data sizes. Zero-length edges between duplicate
    observations are preserved with similarity weight one. If a required
    Gaussian weight underflows to zero, raises ValueError; increase bandwidth
    or rescale X.
    """
    X = _data(X)
    _bandwidth(bandwidth)
    n = len(X)
    if n == 1:
        return sparse.csr_matrix((1, 1))
    distances = cdist(X, X, metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Euclidean distances overflowed; rescale X")
    # Preserve zero-length edges between duplicate points: csgraph.minimum_spanning_tree
    # treats zeros as absent edges, so replace off-diagonal zeros with a positive
    # epsilon strictly smaller than the smallest positive distance.
    nonzero_count = int(np.count_nonzero(distances))
    if nonzero_count == 0:
        rows = np.arange(n - 1, dtype=np.intp)
        cols = np.arange(1, n, dtype=np.intp)
        lengths = np.zeros(n - 1, dtype=float)
    else:
        if nonzero_count == n * (n - 1):
            mst_input = distances
        else:
            min_pos = float(np.min(distances[distances > 0.0]))
            eps_zero = min_pos * 0.5
            mst_input = distances.copy()
            if eps_zero == 0.0:
                mst_input *= 2.0
                eps_zero = min_pos
            off_diag_zero = mst_input == 0.0
            np.fill_diagonal(off_diag_zero, False)
            mst_input[off_diag_zero] = eps_zero
        mst = minimum_spanning_tree(mst_input).tocoo()
        rows, cols = mst.row, mst.col
        lengths = distances[rows, cols]
    bw = _resolve_median_bandwidth(lengths) if bandwidth == "median" else float(bandwidth)
    with np.errstate(over="ignore", under="ignore"):
        values = np.exp(-0.5 * (lengths / bw) ** 2)
    if np.any(values == 0):
        raise ValueError(
            "MST Gaussian weights underflowed to zero; increase bandwidth or rescale X"
        )
    graph = sparse.csr_matrix((values, (rows, cols)), shape=(n, n))
    return (graph + graph.T).tocsr()


def connected_k_neighbors_graph(X, n_neighbors=10, bandwidth=1.0):
    """Union a Gaussian nearest-neighbor graph with its Euclidean MST.

    The returned symmetric CSR adjacency is connected, including for duplicate
    observations. n_neighbors must be positive and is clipped to n_samples-1;
    a singleton returns an empty adjacency. The MST adds at most n_samples-1
    edges, each using the same Gaussian bandwidth as the nearest-neighbor
    graph (when ``bandwidth='median'``, the median kNN distance is shared by
    both graphs). This construction uses O(n_samples²) memory for the exact
    MST. Required MST edge weights that underflow to zero raise ValueError
    instead of returning a disconnected graph.
    """
    X = _data(X)
    _bandwidth(bandwidth)
    k = _neighbors(n_neighbors, "n_neighbors", len(X))
    if len(X) == 1:
        return sparse.csr_matrix((1, 1))
    distances, neighbors_idx = _knn_query(X, k)
    bw = _resolve_median_bandwidth(distances) if bandwidth == "median" else float(bandwidth)
    tree = minimum_spanning_tree_graph(X, bandwidth=bw)
    cols = neighbors_idx.ravel()
    rows = np.repeat(np.arange(len(X)), k)
    with np.errstate(over="ignore", under="ignore"):
        values = np.exp(-0.5 * (distances.ravel() / bw) ** 2)
    directed = sparse.csr_matrix((values, (rows, cols)), shape=(len(X), len(X)))
    neighbors = directed.maximum(directed.T).tocsr()
    neighbors.eliminate_zeros()
    neighbors.sort_indices()
    return neighbors.maximum(tree).tocsr()


def self_tuning_graph(X, n_neighbors=10, scale_neighbors=None):
    """Build a nearest-neighbor graph using local Gaussian distance scales.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real observations.
    n_neighbors : int, default=10
        Number of neighbors defining edges, clipped to n_samples - 1.
    scale_neighbors : int, optional
        Neighbor rank defining each local scale s_i. Defaults to n_neighbors;
        also clipped to n_samples - 1.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (n_samples, n_samples)
        Symmetric union graph with weights exp(-d_ij² / (s_i * s_j)). A
        singleton has no edges. Connectivity is not guaranteed.

    Notes
    -----
    The scale s_i is the distance to the requested nonself neighbor. If that
    distance is zero because of duplicates, use the nearest strictly distinct
    observation. If every observation is identical, use scale one, giving all
    retained edges weight one. These conventions preserve invariance to a
    common positive rescaling of all features. No dense pairwise matrix is
    built; query storage is O(n_samples * max(n_neighbors, scale_neighbors)).
    Very small similarities can underflow to zero and omit edges.
    """
    X = _data(X)
    n = len(X)
    k = _neighbors(n_neighbors, "n_neighbors", n)
    scale_k = _neighbors(
        n_neighbors if scale_neighbors is None else scale_neighbors, "scale_neighbors", n
    )
    if n == 1:
        return sparse.csr_matrix((1, 1))
    query_k = max(k, scale_k)
    distances, neighbors = _knn_query(X, query_k)
    scales = distances[:, scale_k - 1].copy()
    zero = scales == 0
    if np.any(zero):
        distinct = np.unique(X, axis=0)
        if len(distinct) == 1:
            scales[zero] = 1.0
        else:
            distinct_query = _scale_for_knn(distinct)
            with np.errstate(over="ignore", invalid="ignore"):
                shifted_zero = X[zero] - distinct[0]
            if np.isfinite(shifted_zero).all():
                scale_d = float(np.max(np.abs(distinct - distinct[0])))
                zero_query = shifted_zero / scale_d if scale_d > 0.0 else shifted_zero
            else:
                scale_d = float(np.max(np.abs(distinct)))
                zero_query = X[zero] / scale_d if scale_d > 0.0 else X[zero]
            nn_distinct = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(distinct_query)
            fb_idx = nn_distinct.kneighbors(zero_query, return_distance=False)
            with np.errstate(over="ignore", invalid="ignore"):
                fb_diffs = X[zero] - distinct[fb_idx[:, 1]]
            scales[zero] = row_norms(fb_diffs, ord=2)
            if not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError("Local distances overflowed or underflowed; rescale X")
    rows = np.repeat(np.arange(n), k)
    cols = neighbors[:, :k].ravel()
    lengths = distances[:, :k].ravel()
    with np.errstate(over="ignore", under="ignore"):
        values = np.exp(-(lengths / scales[rows]) * (lengths / scales[cols]))
    directed = sparse.csr_matrix((values, (rows, cols)), shape=(n, n))
    graph = directed.maximum(directed.T).tocsr()
    graph.eliminate_zeros()
    return graph
