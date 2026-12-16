"""Convex clustering with certified sparse solvers and scikit-learn estimators."""

from .estimator import ConvexClustering, convex_clustering_path, iter_convex_clustering_path
from .generalized import GeneralizedResult, solve_generalized
from .graph import graph_from_weights, k_neighbors_graph
from .graph_extra import connected_k_neighbors_graph, minimum_spanning_tree_graph, self_tuning_graph
from .legacy import SSNAL
from .missing import MissingResult, solve_missing
from .model_estimators import (
    ConvexBiclustering,
    GeneralizedConvexClustering,
    MissingConvexClustering,
    SparseConvexClustering,
)
from .path import iter_path_summaries, summarize_path
from .problem import ConvexClusteringProblem
from .registry import PACKAGE_VERSION, describe_capabilities, list_solvers
from .screening import (
    EdgeScreeningResult,
    FeatureScreeningResult,
    safe_screen_edges,
    safe_screen_features,
)
from .selection import SelectionResult, select_gamma
from .serialization import StatusCode, result_to_dict, result_to_json
from .solvers import SolverResult, solve
from .structured import StructuredResult, solve_biclustering, solve_sparse

__version__ = PACKAGE_VERSION

__all__ = [
    # Estimators
    "ConvexClustering",
    "MissingConvexClustering",
    "GeneralizedConvexClustering",
    "SparseConvexClustering",
    "ConvexBiclustering",
    # Core Solvers & Paths
    "ConvexClusteringProblem",
    "SolverResult",
    "solve",
    "convex_clustering_path",
    "iter_convex_clustering_path",
    "summarize_path",
    "iter_path_summaries",
    # Graphs
    "graph_from_weights",
    "k_neighbors_graph",
    "connected_k_neighbors_graph",
    "minimum_spanning_tree_graph",
    "self_tuning_graph",
    # Model Variants & Selection
    "MissingResult",
    "solve_missing",
    "GeneralizedResult",
    "solve_generalized",
    "StructuredResult",
    "solve_sparse",
    "solve_biclustering",
    "SelectionResult",
    "select_gamma",
    # Safe Screening
    "EdgeScreeningResult",
    "FeatureScreeningResult",
    "safe_screen_edges",
    "safe_screen_features",
    # Agent Discovery & Serialization
    "StatusCode",
    "describe_capabilities",
    "list_solvers",
    "result_to_dict",
    "result_to_json",
    # Legacy
    "SSNAL",
]
