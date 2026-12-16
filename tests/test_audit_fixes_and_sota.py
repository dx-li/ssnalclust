"""Regression tests for P0 audit fixes and SoTA algorithmic upgrades."""

import time

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial.distance import cdist

from ssnalclust import (
    ConvexBiclustering,
    ConvexClustering,
    ConvexClusteringProblem,
    SparseConvexClustering,
    connected_k_neighbors_graph,
    k_neighbors_graph,
    minimum_spanning_tree_graph,
    safe_screen_edges,
    safe_screen_features,
    solve,
    solve_biclustering,
    solve_generalized,
    solve_missing,
    solve_sparse,
)
from ssnalclust.estimator import _centroid_labels
from ssnalclust.generalized import _certificate_dual, _generalized_diagnostics
from ssnalclust.graph import graph_from_weights
from ssnalclust.prox import penalty_value, project_dual, row_norms
from ssnalclust.solvers import _diagnostics, _newton_operator

# ---------------------------------------------------------------------------
# P0.1: Weak duality violation on offset disconnected components
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["ssnal", "admm", "ama", "fama"])
def test_offset_disconnected_components_preserve_weak_duality(solver):
    X = np.array([[1e14, 0.0], [1e14 + 2.0, 0.0], [-1e14, 0.0], [-1e14 + 2.0, 0.0]])
    W = np.zeros((4, 4))
    W[0, 1] = W[1, 0] = 1.0
    W[2, 3] = W[3, 2] = 1.0
    result = solve(X, weights=W, gamma=2.0, solver=solver, tol=1e-9, max_iter=5000)
    assert result.converged
    assert result.dual_objective <= result.objective + 1e-12
    assert result.gap >= 0.0
    assert_allclose(result.gap, result.objective - result.dual_objective, atol=1e-12, rtol=1e-9)
    expected = np.array([[1e14 + 1.0, 0.0], [1e14 + 1.0, 0.0], [-1e14 + 1.0, 0.0], [-1e14 + 1.0, 0.0]])
    assert_allclose(result.centers, expected, rtol=0.0, atol=1e-6)


def test_diagnostics_adjoint_identity_avoids_offset_cancellation():
    X = np.array([[1e14], [1e14 + 2.0], [-1e14], [-1e14 + 2.0]])
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    b, w = graph_from_weights(W, 4)
    u = np.array([[1e14 + 1.0], [1e14 + 1.0], [-1e14 + 1.0], [-1e14 + 1.0]])
    z = np.array([[-1.0], [-1.0]])
    info = _diagnostics(X, u, z, b, 2.0 * w, "l2", np.ones((4, 1)))
    assert info["dual_objective"] <= info["objective"] + 1e-12
    assert_allclose(info["objective"], 2.0, atol=1e-12)
    assert_allclose(info["dual_objective"], 2.0, atol=1e-12)
    assert info["gap"] == 0.0


# ---------------------------------------------------------------------------
# P0.2: Catastrophic cancellation in KKT edge subgradient residual
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("penalty", ["l1", "l2", "linf"])
def test_kkt_edge_residual_avoids_catastrophic_cancellation(penalty):
    d = np.array([[1e16, 0.0]])
    z = np.array([[-1.0, 0.0]])
    r = np.array([1.0])
    # Exact Moreau-equivalent residual: proj(z + d, r) - z = [1, 0] - [-1, 0] = [2, 0].
    residual = project_dual(z + d, r, penalty) - z
    assert_allclose(residual, [[2.0, 0.0]], atol=1e-14)
    assert_allclose(np.linalg.norm(residual), 2.0, atol=1e-14)

    # Verify solver diagnostics report a nonzero subgradient residual on the same geometry.
    b = sparse.csr_matrix([[1.0, -1.0]])
    x = np.array([[1e16, 0.0], [0.0, 0.0]])
    u = x.copy()
    status_quad = _diagnostics(x, u, z, b, r, penalty, np.ones((2, 1)))
    assert status_quad["kkt_residual"] > 0.0
    status_gen, _, _ = _generalized_diagnostics(x, u, z, b, r, "huber", 1.0, penalty)
    assert status_gen["kkt_residual"] > 0.0


# ---------------------------------------------------------------------------
# P0.3: Overflow-safe row norms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_row_norms_and_penalty_value_handle_extreme_scales(scale):
    vals = np.array([[scale, -scale], [3.0 * scale, 4.0 * scale]])
    expected_l2 = np.array([np.sqrt(2.0) * scale, 5.0 * scale])
    assert_allclose(row_norms(vals, ord=2), expected_l2, rtol=1e-14, atol=0.0)
    assert_allclose(row_norms(vals, ord=1), np.array([2.0 * scale, 7.0 * scale]), rtol=1e-14, atol=0.0)
    assert_allclose(row_norms(vals, ord=np.inf), np.array([scale, 4.0 * scale]), rtol=1e-14, atol=0.0)
    radii = np.array([1.0 / scale, 2.0 / scale])
    assert_allclose(penalty_value(vals, radii, "l2"), np.sqrt(2.0) + 10.0, rtol=1e-14)


def test_diagnostics_overflow_safe_on_large_differences_with_tiny_radii():
    x = np.array([[0.0, 0.0], [1e200, 1e200]])
    b = sparse.csr_matrix([[1.0, -1.0]])
    z = np.zeros((1, 2))
    r = np.array([1e-200])
    info = _diagnostics(x, x, z, b, r, "l2", np.ones((2, 1)))
    assert np.isfinite(info["objective"])
    assert_allclose(info["objective"], np.sqrt(2.0), rtol=1e-14)
    assert np.isfinite(info["kkt_residual"])


# ---------------------------------------------------------------------------
# P0.4: SSNAL outer-loop stagnation exit & scale-invariant CG forcing
# ---------------------------------------------------------------------------


def test_ssnal_stagnation_exits_early_on_precision_limited_input():
    X = np.array([[1e16], [1e16 + 4.0]])
    start = time.perf_counter()
    result = solve(X, gamma=0.5, solver="ssnal", tol=1e-15, max_iter=500)
    elapsed = time.perf_counter() - start
    assert not result.converged
    assert result.n_iter < 25
    assert elapsed < 1.0


def test_ssnal_scale_invariant_cg_on_large_data():
    rng = np.random.default_rng(123)
    X = 1e6 * rng.normal(size=(30, 4))
    W = k_neighbors_graph(X, n_neighbors=5, bandwidth="median")
    result = solve(X, weights=W, gamma=1e5, solver="ssnal", tol=1e-7, max_iter=100)
    assert result.converged
    assert result.relative_gap <= 1e-7
    assert result.kkt_residual <= 1e-7


# ---------------------------------------------------------------------------
# P0.5: _centroid_labels O(n log n) exactness & speed + bandwidth=True check
# ---------------------------------------------------------------------------


def _naive_labels(centers, tol):
    dist = cdist(centers, centers, metric="euclidean")
    adj = sparse.csr_matrix(dist <= tol)
    _, raw = connected_components(adj, directed=False)
    _, first = np.unique(raw, return_index=True)
    relabel = np.empty(len(first), dtype=np.intp)
    relabel[np.argsort(first)] = np.arange(len(first))
    return relabel[raw]


@pytest.mark.parametrize("dim", [1, 2, 5, 10])
def test_centroid_labels_matches_naive_exact_connected_components(dim):
    rng = np.random.default_rng(77 + dim)
    # Mix of tight clusters, bridging chains, near-boundary pairs, and duplicates.
    c1 = rng.normal(scale=0.05, size=(25, dim))
    c2 = c1[0] + 0.19 * np.eye(1, dim) + rng.normal(scale=0.05, size=(25, dim))
    c3 = np.full((10, dim), 5.0)
    chain = np.zeros((15, dim))
    chain[:, 0] = np.linspace(10.0, 10.0 + 14 * 0.095, 15)
    centers = np.vstack([c1, c2, c3, chain])
    for tol in [0.0, 0.08, 0.1, 0.25, 2.0]:
        actual = _centroid_labels(centers, tol)
        expected = _naive_labels(centers, tol)
        assert_array_equal(actual, expected)


def test_centroid_labels_fast_on_8000_nearly_fused_points():
    rng = np.random.default_rng(2026)
    centers = np.vstack([
        rng.normal(loc=k * 10.0, scale=1e-7, size=(2000, 4)) for k in range(4)
    ])
    start = time.perf_counter()
    labels = _centroid_labels(centers, 1e-4)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0
    assert int(labels.max()) + 1 == 4
    expected = np.repeat(np.arange(4), 2000)
    assert_array_equal(labels, expected)


def test_estimator_rejects_boolean_bandwidth():
    with pytest.raises(ValueError, match="bandwidth"):
        ConvexClustering(bandwidth=True).fit([[0.0], [1.0]])
    with pytest.raises(ValueError, match="bandwidth"):
        ConvexClustering(bandwidth=False).fit([[0.0], [1.0]])


# ---------------------------------------------------------------------------
# P0.6: Vectorized linf dual projection, StructuredResult.center_error_bound,
#       PDHG ergonomics, and _certificate_dual local boundary repair
# ---------------------------------------------------------------------------


def test_vectorized_linf_dual_projection_accuracy_and_speed():
    rng = np.random.default_rng(314)
    values = rng.normal(size=(200, 120))
    radii = rng.uniform(0.0, 20.0, size=200)
    radii[:5] = 0.0
    projected = project_dual(values, radii, "linf")
    # Every row must lie in the L1 ball of radius radii[i].
    l1_norms = np.sum(np.abs(projected), axis=1)
    assert np.all(l1_norms <= radii + 1e-12)
    assert_allclose(projected[:5], 0.0, atol=0.0)
    # Idempotence & optimality against Moreau decomposition.
    assert_allclose(project_dual(projected, radii, "linf"), projected, atol=1e-12)
    # Verify cancellation-free behavior at 1e200.
    huge = project_dual(np.array([[1e200, -1e200, 0.0]]), np.array([1.0]), "linf")
    assert_allclose(huge, [[0.5, -0.5, 0.0]], rtol=1e-14, atol=0.0)


def test_structured_center_error_bound_and_estimator_attribute():
    rng = np.random.default_rng(88)
    X = rng.normal(size=(8, 4))
    res_sparse = solve_sparse(X, gamma=0.2, alpha=0.5, tol=1e-8)
    assert_allclose(res_sparse.center_error_bound, np.sqrt(2.0 * res_sparse.gap))
    res_bi = solve_biclustering(X, gamma_row=0.2, gamma_col=0.2, tol=1e-8)
    assert_allclose(res_bi.center_error_bound, np.sqrt(2.0 * res_bi.gap))

    est_s = SparseConvexClustering(gamma=0.2, alpha=0.5, tol=1e-7).fit(X)
    assert_allclose(est_s.center_error_bound_, est_s.result_.center_error_bound)
    est_b = ConvexBiclustering(gamma_row=0.2, gamma_col=0.2, tol=1e-7).fit(X)
    assert_allclose(est_b.center_error_bound_, est_b.result_.center_error_bound)


def test_pdhg_ergonomics_warm_start_history_and_check_every():
    rng = np.random.default_rng(55)
    X = rng.normal(size=(6, 3))
    W = np.ones((6, 6)) - np.eye(6)

    # solve_missing
    Xm = X.copy()
    Xm[0, 0] = np.nan
    r1 = solve_missing(Xm, W, gamma=0.3, tol=1e-6, store_history=False, check_every=5)
    assert r1.converged and r1.history == []
    r2 = solve_missing(Xm, W, gamma=0.3, tol=1e-6, x0=r1.centers, dual0=r1.dual)
    assert r2.converged and r2.n_iter == 0

    # solve_generalized
    g1 = solve_generalized(X, W, gamma=0.3, loss="huber", tol=1e-6, store_history=False, check_every=2)
    assert g1.converged and g1.history == []
    g2 = solve_generalized(X, W, gamma=0.3, loss="huber", tol=1e-6, x0=g1.centers, dual0=g1.dual)
    assert g2.converged and g2.n_iter == 0

    # solve_sparse & solve_biclustering
    s1 = solve_sparse(X, W, gamma=0.2, alpha=0.3, tol=1e-6, store_history=False, check_every=4)
    assert s1.converged and s1.history == []
    s2 = solve_sparse(X, W, gamma=0.2, alpha=0.3, tol=1e-6, x0=s1.centers, dual0=s1.duals)
    assert s2.converged and s2.n_iter == 0

    b1 = solve_biclustering(X, W, gamma_row=0.2, gamma_col=0.2, tol=1e-6, store_history=False, check_every=4)
    assert b1.converged and b1.history == []
    b2 = solve_biclustering(X, W, gamma_row=0.2, gamma_col=0.2, tol=1e-6, x0=b1.centers, dual0=b1.duals)
    assert b2.converged and b2.n_iter == 0


@pytest.mark.parametrize("loss", ["logistic", "poisson"])
def test_certificate_dual_local_boundary_repair_avoids_global_collapse(loss):
    # Node 0 is on boundary x=0 with tiny +1e-16 glitch on edge (0, 1);
    # edge (1, 2) is strictly feasible and must NOT be zeroed out!
    x = np.array([[0.0], [0.5], [1.0]])
    b = sparse.csr_matrix([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    dual = np.array([[1e-16], [-0.3]])
    repaired, divergence, scale = _certificate_dual(x, b, dual, np.ones(2), loss, 1.0, "l2")
    assert scale == 1.0
    assert_allclose(repaired[1, 0], -0.3)
    assert np.all(divergence <= x)
    if loss == "logistic":
        assert np.all(divergence >= x - 1.0)


# ---------------------------------------------------------------------------
# SoTA.1: Fused-Laplacian Sparse LU Preconditioner + Adaptive sigma in SSNAL
# ---------------------------------------------------------------------------


def test_ssnal_sparse_lu_preconditioner_dramatically_reduces_cg_iterations():
    rng = np.random.default_rng(999)
    n, d = 120, 4
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.3, size=(60, d)),
        rng.normal(loc=4.0, scale=0.3, size=(60, d)),
    ])
    W = k_neighbors_graph(X, n_neighbors=8, bandwidth=1.5)
    b, edge_weights = graph_from_weights(W, n)
    radii = 2.0 * edge_weights
    mass = np.ones((n, 1))
    sigma = 1e4
    # Construct a partially fused iterate so |F| is large (stiff O(sigma) subspace).
    u = np.vstack([np.zeros((60, d)), np.full((60, d), 4.0)]) + rng.normal(scale=1e-5, size=(n, d))
    z = np.zeros((b.shape[0], d))
    hessian, lu_prec = _newton_operator(u, z, b, radii, sigma, mass)

    # Compare CG iterations with LU preconditioner vs diagonal Jacobi preconditioner.
    rhs = rng.normal(size=u.size)
    lu_iters = []
    sol_lu, info_lu = cg(hessian, rhs, M=lu_prec, rtol=1e-8, atol=0.0, maxiter=500, callback=lambda _: lu_iters.append(1))
    assert info_lu == 0

    # Diagonal Jacobi baseline:
    q = sigma * (b @ u) + z
    norms = row_norms(q, ord=2)
    outside = norms > radii
    scale = np.where(outside, radii / np.maximum(norms, 1e-300), 1.0)
    unit = np.where(outside[:, None], q / np.maximum(norms[:, None], 1e-300), 0.0)
    diag = (mass + sigma * (b.power(2).T @ (scale[:, None] * (1.0 - unit**2)))).ravel()
    jacobi_prec = LinearOperator(hessian.shape, matvec=lambda v: v / diag, dtype=float)
    jac_iters = []
    cg(hessian, rhs, M=jacobi_prec, rtol=1e-8, atol=0.0, maxiter=500, callback=lambda _: jac_iters.append(1))
    assert len(lu_iters) < len(jac_iters) / 5
    assert_allclose(hessian @ sol_lu, rhs, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# SoTA.2: Smooth Generalized Loss SSNAL & Diagonally Preconditioned PDHG
# ---------------------------------------------------------------------------


def test_generalized_ssnal_solves_90_point_poisson_in_tens_of_iterations():
    rng = np.random.default_rng(42)
    n = 90
    rates = np.concatenate([np.full(30, 15.0), np.full(30, 400.0), np.full(30, 3500.0)])
    X = rng.poisson(rates)[:, None].astype(float)
    # Chain graph
    idx = np.arange(n - 1)
    W = sparse.csr_matrix(
        (np.ones(2 * (n - 1)), (np.concatenate([idx, idx + 1]), np.concatenate([idx + 1, idx]))),
        shape=(n, n),
    )
    res_ssnal = solve_generalized(X, W, gamma=10.0, loss="poisson", solver="ssnal", tol=1e-7, max_iter=200)
    assert res_ssnal.converged
    assert res_ssnal.n_iter < 80
    assert res_ssnal.relative_gap <= 1e-7
    assert res_ssnal.kkt_residual <= 1e-7


@pytest.mark.parametrize("loss", ["huber", "logistic", "poisson"])
def test_generalized_ssnal_matches_pdhg(loss):
    rng = np.random.default_rng(101)
    if loss == "huber":
        X = rng.normal(size=(8, 2))
    elif loss == "logistic":
        X = rng.uniform(0.1, 0.9, size=(8, 2))
    else:
        X = rng.uniform(0.5, 5.0, size=(8, 2))
    W = k_neighbors_graph(X, n_neighbors=3, bandwidth="median")
    r_ssnal = solve_generalized(X, W, gamma=0.5, loss=loss, solver="ssnal", tol=1e-8, max_iter=500)
    r_pdhg = solve_generalized(X, W, gamma=0.5, loss=loss, solver="pdhg", tol=1e-8, max_iter=20000)
    assert r_ssnal.converged and r_pdhg.converged
    assert_allclose(r_ssnal.objective, r_pdhg.objective, rtol=1e-6, atol=1e-6)
    if loss != "huber":
        assert_allclose(r_ssnal.centers, r_pdhg.centers, rtol=1e-4, atol=1e-4)


def test_generalized_ssnal_rejects_non_l2_penalty():
    with pytest.raises(ValueError, match="penalty='l2'"):
        solve_generalized([[0.0], [1.0]], loss="huber", penalty="l1", solver="ssnal")


# ---------------------------------------------------------------------------
# SoTA.4: Safe Gap Screening soundness against exact CVXPY optima
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_weight", [None, [0.5, 1.0, 2.0, 0.7, 1.5, 3.0]])
@pytest.mark.parametrize("max_iter", [2, 200])
def test_safe_screen_edges_sound_against_cvxpy(sample_weight, max_iter):
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(707)
    X = np.vstack([rng.normal(loc=0.0, scale=0.2, size=(3, 3)), rng.normal(loc=6.0, scale=0.2, size=(3, 3))])
    W = np.ones((6, 6)) - np.eye(6)
    problem = ConvexClusteringProblem(X, W, sample_weight=sample_weight)
    result = problem.solve(gamma=0.4, solver="admm", tol=1e-10, max_iter=max_iter)
    screening = safe_screen_edges(problem, result)

    # Exact CVXPY optimum
    mass = np.ones(6) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    u = cp.Variable(X.shape)
    obj = 0.5 * cp.sum(cp.multiply(mass[:, None], cp.square(u - X)))
    edges = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    obj += 0.4 * sum(cp.norm(u[i] - u[j], 2) for i, j in edges)
    cp_prob = cp.Problem(cp.Minimize(obj))
    cp_prob.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    assert cp_prob.status == cp.OPTIMAL
    true_edge_norms = row_norms(problem._b @ u.value, ord=2)

    # Zero false positives: every screened edge MUST be strictly unfused at U*!
    assert np.all(true_edge_norms[screening.strictly_unfused_mask] > 1e-5)
    assert screening.n_screened_unfused == int(np.count_nonzero(screening.strictly_unfused_mask))
    assert screening.n_edges == problem.n_edges
    if max_iter == 200:
        # At tight convergence, inter-cluster edges are certified unfused.
        assert screening.n_screened_unfused >= 9


def test_safe_screen_features_sound_against_cvxpy_and_counterexample():
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(808)
    # 2 strong signal features, 3 weak noise features (norm < alpha)
    X = np.hstack([
        np.vstack([rng.normal(loc=-4.0, scale=0.3, size=(5, 2)), rng.normal(loc=4.0, scale=0.3, size=(5, 2))]),
        rng.normal(scale=0.05, size=(10, 3)),
    ])
    fw = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    alpha = 1.5
    res = solve_sparse(X, gamma=0.2, alpha=alpha, feature_weights=fw, tol=1e-9, max_iter=5000)
    assert res.converged
    scr = safe_screen_features(X, res, feature_weights=fw, alpha=alpha)

    C = X - X.mean(axis=0)
    u = cp.Variable(X.shape)
    obj = 0.5 * cp.sum_squares(u - C)
    obj += 0.2 * sum(cp.norm(u[i] - u[j], 2) for i in range(10) for j in range(i + 1, 10))
    obj += alpha * sum(fw[j] * cp.norm(u[:, j], 2) for j in range(5))
    cp_prob = cp.Problem(cp.Minimize(obj))
    cp_prob.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    true_norms = row_norms(u.value.T, ord=2)

    assert np.all(true_norms[scr.strictly_zero_mask] <= 1e-8)
    assert np.all(true_norms[scr.strictly_nonzero_mask] > 1e-5)
    assert np.all(true_norms <= scr.feature_norm_upper_bounds + 1e-8)
    assert scr.n_screened_zero == 3
    assert scr.n_screened_nonzero == 2
    assert not np.any(scr.strictly_zero_mask & scr.strictly_nonzero_mask)

    # Adversarial d=2 counterexample where U*[:, 0] is tiny but strictly nonzero (~7.5e-6):
    # safe_screen_features MUST NOT falsely mark feature 0 as strictly zero!
    C_adv = np.array([[-0.3536, -10.36], [0.3536, 10.36]])
    res_adv = solve_sparse(C_adv, gamma=10.0, alpha=0.5, tol=1e-12, max_iter=10000)
    scr_adv = safe_screen_features(C_adv, res_adv, alpha=0.5)
    assert not scr_adv.strictly_zero_mask[0]
    assert not scr_adv.strictly_zero_mask[1]

    # 1D dynamic dual-ball zero screening: ||C||_2 = sqrt(8) > alpha=0.5, yet gamma=2 zeroes U*.
    C_1d = np.array([[-2.0], [2.0]])
    res_1d = solve_sparse(C_1d, gamma=2.0, alpha=0.5, tol=1e-9, max_iter=5000)
    assert res_1d.converged
    scr_1d = safe_screen_features(C_1d, res_1d, alpha=0.5)
    assert scr_1d.strictly_zero_mask[0]


# ---------------------------------------------------------------------------
# SoTA.5: Ergonomic Graph & Bandwidth Improvements
# ---------------------------------------------------------------------------


def test_median_bandwidth_is_scale_invariant_across_graph_builders_and_estimator():
    rng = np.random.default_rng(505)
    X = rng.normal(size=(25, 6))
    for builder in (
        lambda a: k_neighbors_graph(a, n_neighbors=5, bandwidth="median"),
        lambda a: connected_k_neighbors_graph(a, n_neighbors=5, bandwidth="median"),
        lambda a: minimum_spanning_tree_graph(a, bandwidth="median"),
    ):
        g1 = builder(X)
        g2 = builder(1000.0 * X)
        assert_allclose(g1.toarray(), g2.toarray(), rtol=1e-13, atol=1e-14)
    model = ConvexClustering(gamma=0.5, n_neighbors=5, bandwidth="median").fit(X)
    assert model.converged_
    assert model.weights_.nnz > 0


def test_mst_csgraph_exact_on_duplicates_and_random_data():
    rng = np.random.default_rng(606)
    X = np.vstack([rng.normal(size=(30, 4)), np.zeros((5, 4))])
    W = minimum_spanning_tree_graph(X, bandwidth=2.0)
    assert connected_components(W, directed=False)[0] == 1
    edges = sparse.triu(W).tocoo()
    assert len(edges.data) == len(X) - 1
    dists = cdist(X, X)
    # The 5 duplicate zero points connect at cost 0, so the true Euclidean MST
    # length equals the MST length of the 31 distinct points.
    unique_dists = cdist(X[:31], X[:31])
    expected_total = minimum_spanning_tree(unique_dists).sum()
    actual_total = dists[edges.row, edges.col].sum()
    assert_allclose(actual_total, expected_total, rtol=1e-13)
    # Exactly 4 zero-length edges (weight 1.0) connect the 5 duplicates.
    assert int(np.count_nonzero(edges.data == 1.0)) == 4
