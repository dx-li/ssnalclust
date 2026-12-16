"""Machine-readable capability and solver discovery for ``ssnalclust``."""

from copy import deepcopy

PACKAGE_VERSION = "0.2.0"

_SOLVER_SPECS = [
    {
        "name": "ssnal",
        "method": (
            "Semismooth Newton Augmented Lagrangian with fused-Laplacian sparse LU "
            "preconditioning and adaptive penalty parameter"
        ),
        "models": ["complete", "generalized"],
        "penalties": ["l2"],
        "model_penalties": {
            "complete": ["l2"],
            "generalized": ["l2"],
        },
        "losses": ["squared", "huber", "logistic", "poisson"],
        "default_for": ["complete", "generalized"],
        "supports_warm_start": True,
        "supports_streaming_path": True,
    },
    {
        "name": "admm",
        "method": (
            "Over-relaxed Alternating Direction Method of Multipliers (alpha=1.6) "
            "with cached sparse factorization"
        ),
        "models": ["complete"],
        "penalties": ["l1", "l2", "linf"],
        "model_penalties": {
            "complete": ["l1", "l2", "linf"],
        },
        "losses": ["squared"],
        "default_for": [],
        "supports_warm_start": True,
        "supports_streaming_path": True,
    },
    {
        "name": "ama",
        "method": "Dual projected gradient (Alternating Minimization Algorithm)",
        "models": ["complete"],
        "penalties": ["l1", "l2", "linf"],
        "model_penalties": {
            "complete": ["l1", "l2", "linf"],
        },
        "losses": ["squared"],
        "default_for": [],
        "supports_warm_start": True,
        "supports_streaming_path": True,
    },
    {
        "name": "fama",
        "method": (
            "Fast AMA with FISTA momentum and O'Donoghue-Candes adaptive gradient restart"
        ),
        "models": ["complete"],
        "penalties": ["l1", "l2", "linf"],
        "model_penalties": {
            "complete": ["l1", "l2", "linf"],
        },
        "losses": ["squared"],
        "default_for": [],
        "supports_warm_start": True,
        "supports_streaming_path": True,
    },
    {
        "name": "pdhg",
        "method": (
            "Primal-Dual Hybrid Gradient (Chambolle-Pock) with diagonal preconditioning "
            "or residual-balanced step sizes"
        ),
        "models": ["missing", "generalized", "sparse", "biclustering"],
        "penalties": ["l1", "l2", "linf"],
        "model_penalties": {
            "missing": ["l1", "l2", "linf"],
            "generalized": ["l1", "l2", "linf"],
            "sparse": ["l2"],
            "biclustering": ["l2"],
        },
        "losses": ["squared", "huber", "logistic", "poisson"],
        "default_for": ["missing", "sparse", "biclustering"],
        "supports_warm_start": True,
        "supports_streaming_path": False,
    },
]

_CAPABILITIES = {
    "package": "ssnalclust",
    "version": PACKAGE_VERSION,
    "data_layout": "rows_are_samples",
    "models": {
        "complete": {
            "description": "Squared-loss convex clustering with optional positive sample weights",
            "objective": "0.5 * sum_i m_i ||U_i - X_i||_2^2 + gamma * sum_{i<j} w_ij ||U_i - U_j||_q",
            "solver_function": "solve",
            "problem_class": "ConvexClusteringProblem",
            "estimator": "ConvexClustering",
            "result_class": "SolverResult",
            "solvers": ["ssnal", "admm", "ama", "fama"],
            "default_solver": "ssnal",
            "penalties": ["l1", "l2", "linf"],
            "losses": ["squared"],
            "certificates": [
                "primal_dual_gap",
                "relative_gap",
                "kkt_residual",
                "center_error_bound",
                "safe_edge_screening",
            ],
            "supports_missing_entries": False,
            "supports_sample_weight": True,
            "supports_warm_start": True,
            "supports_streaming_path": True,
        },
        "missing": {
            "description": "Masked squared-loss convex clustering for partially observed matrices",
            "objective": "0.5 * sum_{(i,j) in Omega} (U_ij - X_ij)^2 + gamma * sum_{e} w_e ||(B U)_e||_q",
            "solver_function": "solve_missing",
            "estimator": "MissingConvexClustering",
            "result_class": "MissingResult",
            "solvers": ["pdhg"],
            "default_solver": "pdhg",
            "penalties": ["l1", "l2", "linf"],
            "losses": ["squared"],
            "certificates": [
                "observed_range_box_gap",
                "relative_gap",
                "kkt_residual",
            ],
            "supports_missing_entries": True,
            "supports_sample_weight": False,
            "supports_warm_start": True,
            "supports_streaming_path": False,
        },
        "generalized": {
            "description": "Convex clustering with Huber, Bernoulli-logistic, or Poisson fidelity",
            "objective": "sum_{i,j} ell(U_ij; X_ij) + gamma * sum_e w_e ||(B U)_e||_q",
            "solver_function": "solve_generalized",
            "estimator": "GeneralizedConvexClustering",
            "result_class": "GeneralizedResult",
            "solvers": ["ssnal", "pdhg"],
            "default_solver": "ssnal",
            "penalties": ["l1", "l2", "linf"],
            "losses": ["huber", "logistic", "poisson"],
            "certificates": [
                "loss_conjugate_gap",
                "relative_gap",
                "kkt_residual",
            ],
            "supports_missing_entries": False,
            "supports_sample_weight": False,
            "supports_warm_start": True,
            "supports_streaming_path": False,
        },
        "sparse": {
            "description": "Feature-group sparse convex clustering on column-centered data",
            "objective": (
                "0.5 * ||U - C||_F^2 + gamma * sum_e w_e ||(B U)_e||_2 "
                "+ alpha * sum_j v_j ||U_{:,j}||_2"
            ),
            "solver_function": "solve_sparse",
            "estimator": "SparseConvexClustering",
            "result_class": "StructuredResult",
            "solvers": ["pdhg"],
            "default_solver": "pdhg",
            "penalties": ["l2"],
            "losses": ["squared"],
            "certificates": [
                "structured_primal_dual_gap",
                "relative_gap",
                "kkt_residual",
                "center_error_bound",
                "safe_feature_screening",
            ],
            "supports_missing_entries": False,
            "supports_sample_weight": False,
            "supports_warm_start": True,
            "supports_streaming_path": False,
        },
        "biclustering": {
            "description": "Simultaneous row and column convex fusion on matrices",
            "objective": (
                "0.5 * ||U - X||_F^2 + gamma_row * sum_e w_e ||(B_r U)_e||_2 "
                "+ gamma_col * sum_f v_f ||(B_c U^T)_f||_2"
            ),
            "solver_function": "solve_biclustering",
            "estimator": "ConvexBiclustering",
            "result_class": "StructuredResult",
            "solvers": ["pdhg"],
            "default_solver": "pdhg",
            "penalties": ["l2"],
            "losses": ["squared"],
            "certificates": [
                "structured_primal_dual_gap",
                "relative_gap",
                "kkt_residual",
                "center_error_bound",
            ],
            "supports_missing_entries": False,
            "supports_sample_weight": False,
            "supports_warm_start": True,
            "supports_streaming_path": False,
        },
    },
    "solvers": _SOLVER_SPECS,
    "penalties": ["l1", "l2", "linf"],
    "losses": ["squared", "huber", "logistic", "poisson"],
    "estimators": [
        "ConvexClustering",
        "MissingConvexClustering",
        "GeneralizedConvexClustering",
        "SparseConvexClustering",
        "ConvexBiclustering",
    ],
    "graphs": [
        {
            "name": "k_neighbors_graph",
            "description": "Symmetric Gaussian-weighted union of k-nearest neighbors",
            "supports_median_bandwidth": True,
        },
        {
            "name": "connected_k_neighbors_graph",
            "description": "Union of Gaussian kNN graph and exact Euclidean minimum spanning tree",
            "supports_median_bandwidth": True,
        },
        {
            "name": "minimum_spanning_tree_graph",
            "description": "Gaussian-weighted exact Euclidean minimum spanning tree",
            "supports_median_bandwidth": True,
        },
        {
            "name": "self_tuning_graph",
            "description": "Locally scaled Gaussian kNN graph using per-point neighbor scales",
            "supports_median_bandwidth": False,
        },
        {
            "name": "graph_from_weights",
            "description": "Validate adjacency and build oriented incidence matrix B and weights",
            "supports_median_bandwidth": False,
        },
    ],
    "screening": [
        {
            "name": "safe_screen_edges",
            "model": "complete",
            "result_class": "EdgeScreeningResult",
            "guarantee": "Certifies U*_i != U*_j at the exact global minimizer",
        },
        {
            "name": "safe_screen_features",
            "model": "sparse",
            "result_class": "FeatureScreeningResult",
            "guarantee": "Certifies U*[:, j] == 0 or U*[:, j] != 0 at the exact global minimizer",
        },
    ],
    "selection": {
        "function": "select_gamma",
        "result_class": "SelectionResult",
        "method": "Entry-holdout validation MSE for missing-data convex clustering",
    },
    "certificates": {
        "primal_dual_gap": "Nonnegative Fenchel-slack duality gap P(U) - D(Z)",
        "relative_gap": "gap / (1 + |P(U)| + |D(Z)|)",
        "kkt_residual": "Maximum normalized stationarity and Moreau edge-proximal residual",
        "center_error_bound": "sqrt(2 * gap / strong_convexity) Frobenius bound on ||U - U*||_F",
        "observed_range_box_gap": "Exact duality gap on the equivalent per-component observed-range box",
        "loss_conjugate_gap": "Feasible loss-specific Fenchel conjugate duality gap",
        "structured_primal_dual_gap": "Multi-term Fenchel-slack duality gap for sparse/biclustering",
    },
    "status_codes": ["converged", "stagnated", "max_iter", "precision_limit", "failed"],
    "cli": {
        "command": "ssnalclust",
        "subcommands": ["capabilities", "fit", "path", "doctor"],
    },
    "formal_verification": {
        "system": "Lean 4 + Mathlib",
        "toolchain": "leanprover/lean4:v4.36.0",
        "directory": "formal/SsnalClustFormal",
        "sorry_count": 0,
        "module_count": 4,
        "theorem_count": 62,
        "modules": [
            {
                "name": "Moreau.lean",
                "path": "formal/SsnalClustFormal/Moreau.lean",
                "theorems": 23,
                "scope": "L2/L1 Moreau decomposition, scale invariance, KKT proximal equivalence",
            },
            {
                "name": "Duality.lean",
                "path": "formal/SsnalClustFormal/Duality.lean",
                "theorems": 11,
                "scope": "Graph adjoint identity, weak duality, Fenchel slack, strong convexity, center error bound, safe edge separation",
            },
            {
                "name": "NewtonOperator.lean",
                "path": "formal/SsnalClustFormal/NewtonOperator.lean",
                "theorems": 10,
                "scope": "Clarke Jacobian symmetry/PSD bounds, SSNAL Hessian strict PD, fused-Laplacian preconditioner dominance",
            },
            {
                "name": "MissingBox.lean",
                "path": "formal/SsnalClustFormal/MissingBox.lean",
                "theorems": 18,
                "scope": "Observed-range box clipping non-increase for L1/L2/Linf and exact boxed dual slacks",
            },
        ],
    },
}


def describe_capabilities():
    """Return a JSON-serializable catalog of models, solvers, certificates, and proofs.

    Returns
    -------
    dict
        Deep copy of the structured capability manifest covering model families,
        solvers, penalties, losses, estimators, certificates, safe screening,
        CLI subcommands, and Lean 4 formalization references.
    """
    return deepcopy(_CAPABILITIES)


def list_solvers(model=None, penalty=None):
    """Return structured solver specifications filtered by model family and/or penalty.

    Parameters
    ----------
    model : str, optional
        Filter to solvers supporting this model family (e.g. ``'complete'``,
        ``'missing'``, ``'generalized'``, ``'sparse'``, ``'biclustering'``).
    penalty : str, optional
        Filter to solvers supporting this edge norm (``'l1'``, ``'l2'``, ``'linf'``).
        When ``model`` is also provided, checks compatibility for that specific
        model-solver pair.

    Returns
    -------
    list of dict
        Matching solver specifications as fresh dictionaries.
    """
    matches = []
    for spec in _SOLVER_SPECS:
        if model is not None and model not in spec["models"]:
            continue
        if penalty is not None:
            if model is not None:
                supported = spec["model_penalties"].get(model, [])
            else:
                supported = spec["penalties"]
            if penalty not in supported:
                continue
        matches.append(deepcopy(spec))
    return matches
