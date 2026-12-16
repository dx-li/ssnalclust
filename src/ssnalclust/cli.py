"""Command-line interface for ``ssnalclust``."""

import argparse
import csv
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import sparse

from .estimator import _centroid_labels
from .generalized import solve_generalized
from .graph import k_neighbors_graph
from .missing import solve_missing
from .path import iter_path_summaries
from .problem import ConvexClusteringProblem
from .registry import PACKAGE_VERSION, describe_capabilities, list_solvers
from .screening import safe_screen_edges, safe_screen_features
from .serialization import _json_sanitize, result_to_dict
from .structured import solve_biclustering, solve_sparse


def _parse_bandwidth(value):
    if value == "median":
        return "median"
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid bandwidth {value!r}: expected 'median' or a positive float") from exc
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"Invalid bandwidth {value!r}: expected 'median' or a positive float")
    return parsed


def _parse_csv_cell(cell):
    text = cell.strip()
    if text == "" or text.lower() in ("nan", "na", "null", "none"):
        return float("nan")
    return float(text)


def _load_csv(path):
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Input file {path} is empty")
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    rows = list(csv.reader(lines, delimiter=delimiter))
    if not rows:
        raise ValueError(f"Input file {path} contains no rows")
    # Detect and skip an optional header row.
    start = 0
    try:
        [_parse_csv_cell(cell) for cell in rows[0]]
    except ValueError:
        start = 1
    data_rows = rows[start:]
    if not data_rows:
        raise ValueError(f"Input file {path} contains only a header row")
    width = len(data_rows[0])
    if width == 0 or any(len(row) != width for row in data_rows):
        raise ValueError(f"Input file {path} has inconsistent column counts")
    parsed = [[_parse_csv_cell(cell) for cell in row] for row in data_rows]
    return np.asarray(parsed, dtype=float)


def _load_json_array(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "X" in payload:
            payload = payload["X"]
        elif "data" in payload:
            payload = payload["data"]
        else:
            raise ValueError("JSON object input must contain an 'X' or 'data' 2D array")
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], list):
        raise ValueError("JSON input must be a nonempty 2D array")
    converted = [
        [float("nan") if val is None else float(val) for val in row]
        for row in payload
    ]
    return np.asarray(converted, dtype=float)


def load_array(path_str):
    """Load a 2D numeric array from ``.csv``, ``.tsv``, ``.npy``, ``.npz``, or ``.json``."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        array = _load_csv(path)
    elif suffix == ".npy":
        array = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f"NPZ archive {path} contains no arrays")
            key = "X" if "X" in archive.files else archive.files[0]
            array = np.asarray(archive[key], dtype=float)
    elif suffix == ".json":
        array = _load_json_array(path)
    else:
        raise ValueError(
            f"Unsupported input format {suffix!r}; supported formats: .csv, .tsv, .npy, .npz, .json"
        )
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"Input data must be a nonempty 2D array, got shape {array.shape}")
    return array


def _build_knn_graph(X, n_neighbors, bandwidth):
    n_samples = X.shape[0]
    if n_samples == 1:
        return sparse.csr_matrix((1, 1))
    k = min(n_neighbors, n_samples - 1)
    return k_neighbors_graph(X, n_neighbors=k, bandwidth=bandwidth)


def _complete_exogenous_graph(n_samples):
    if n_samples == 1:
        return sparse.csr_matrix((1, 1))
    adj = np.ones((n_samples, n_samples), dtype=float) - np.eye(n_samples, dtype=float)
    return sparse.csr_matrix(adj)


def _emit_json(payload):
    print(json.dumps(_json_sanitize(payload), indent=2, allow_nan=False))


def _save_output(output_path, payload, centers, labels):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".json":
        path.write_text(
            json.dumps(_json_sanitize(payload), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    elif suffix == ".npz":
        np.savez(path, centers=centers, labels=labels)
    elif suffix == ".csv":
        np.savetxt(path, centers, delimiter=",")
    else:
        raise ValueError(f"Unsupported output format {suffix!r}; use .json, .npz, or .csv")


def _cmd_capabilities(args):
    caps = describe_capabilities()
    if args.json:
        _emit_json(caps)
        return 0
    print(f"ssnalclust {caps['version']} ({caps['data_layout']})")
    print("\nModels:")
    for name, spec in caps["models"].items():
        solvers = ", ".join(spec["solvers"])
        losses = ", ".join(spec["losses"])
        penalties = ", ".join(spec["penalties"])
        print(
            f"  - {name:12s} | estimator={spec['estimator']} | "
            f"solvers=[{solvers}] | losses=[{losses}] | penalties=[{penalties}]"
        )
    print("\nSolvers:")
    for spec in caps["solvers"]:
        models = ", ".join(spec["models"])
        penalties = ", ".join(spec["penalties"])
        print(f"  - {spec['name']:6s} | models=[{models}] | penalties=[{penalties}]")
        print(f"           {spec['method']}")
    fv = caps["formal_verification"]
    print(
        f"\nFormal verification: {fv['system']} ({fv['module_count']} modules, "
        f"{fv['theorem_count']} theorems/lemmas, {fv['sorry_count']} sorrys)"
    )
    return 0


def _cmd_fit(args):
    X = load_array(args.input_path)
    n_samples, n_features = X.shape
    bandwidth = _parse_bandwidth(args.bandwidth)

    # Infer model='generalized' if --model was not specified explicitly and a non-squared loss was requested.
    model = args.model
    loss = args.loss
    if model is None:
        if loss in ("huber", "logistic", "poisson"):
            model = "generalized"
        else:
            model = "complete"
    if loss is None:
        loss = "huber" if model == "generalized" else "squared"

    if model != "generalized" and loss != "squared":
        raise ValueError(f"--loss {loss!r} is only valid with --model generalized")
    if model == "generalized" and loss == "squared":
        raise ValueError("--model generalized requires --loss huber, logistic, or poisson")

    screening_payload = None
    graph_mode = "knn"

    if model == "complete":
        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN/Inf; use --model missing for partially observed data")
        chosen_solver = (
            ("ssnal" if args.penalty == "l2" else "admm")
            if args.solver == "auto"
            else args.solver
        )
        if chosen_solver not in ("ssnal", "admm", "ama", "fama"):
            raise ValueError(f"Solver {chosen_solver!r} is not supported for --model complete")
        max_iter = args.max_iter if args.max_iter is not None else (200 if chosen_solver == "ssnal" else 5000)
        W = _build_knn_graph(X, args.n_neighbors, bandwidth)
        problem = ConvexClusteringProblem(X, weights=W)
        result = problem.solve(
            gamma=args.gamma,
            penalty=args.penalty,
            solver=chosen_solver,
            tol=args.tol,
            max_iter=max_iter,
            store_history=False,
        )
        if args.screen:
            screening_payload = safe_screen_edges(problem, result).to_dict(include_arrays=False)
    elif model == "missing":
        chosen_solver = "pdhg" if args.solver == "auto" else args.solver
        if chosen_solver != "pdhg":
            raise ValueError("Only solver='pdhg' (or 'auto') is supported for --model missing")
        max_iter = args.max_iter if args.max_iter is not None else 10000
        W = _complete_exogenous_graph(n_samples)
        graph_mode = "complete_exogenous"
        result = solve_missing(
            X,
            weights=W,
            gamma=args.gamma,
            penalty=args.penalty,
            tol=args.tol,
            max_iter=max_iter,
            store_history=False,
        )
    elif model == "generalized":
        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN/Inf; --model generalized requires finite data")
        chosen_solver = args.solver
        if chosen_solver not in ("auto", "ssnal", "pdhg"):
            raise ValueError("Solver for --model generalized must be 'auto', 'ssnal', or 'pdhg'")
        resolved = ("ssnal" if args.penalty == "l2" else "pdhg") if chosen_solver == "auto" else chosen_solver
        max_iter = args.max_iter if args.max_iter is not None else (200 if resolved == "ssnal" else 10000)
        W = _build_knn_graph(X, args.n_neighbors, bandwidth)
        result = solve_generalized(
            X,
            weights=W,
            gamma=args.gamma,
            loss=loss,
            huber_delta=args.huber_delta,
            penalty=args.penalty,
            solver=chosen_solver,
            tol=args.tol,
            max_iter=max_iter,
            store_history=False,
        )
        chosen_solver = resolved
    elif model == "sparse":
        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN/Inf; --model sparse requires finite data")
        chosen_solver = "pdhg" if args.solver == "auto" else args.solver
        if chosen_solver != "pdhg":
            raise ValueError("Only solver='pdhg' (or 'auto') is supported for --model sparse")
        if args.penalty != "l2":
            raise ValueError("--model sparse supports penalty='l2'")
        max_iter = args.max_iter if args.max_iter is not None else 10000
        W = _build_knn_graph(X, args.n_neighbors, bandwidth)
        result = solve_sparse(
            X,
            weights=W,
            gamma=args.gamma,
            alpha=args.alpha,
            tol=args.tol,
            max_iter=max_iter,
            store_history=False,
        )
        if args.screen:
            screening_payload = safe_screen_features(
                X, result, alpha=args.alpha
            ).to_dict(include_arrays=False)
    elif model == "biclustering":
        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN/Inf; --model biclustering requires finite data")
        chosen_solver = "pdhg" if args.solver == "auto" else args.solver
        if chosen_solver != "pdhg":
            raise ValueError("Only solver='pdhg' (or 'auto') is supported for --model biclustering")
        if args.penalty != "l2":
            raise ValueError("--model biclustering supports penalty='l2'")
        max_iter = args.max_iter if args.max_iter is not None else 10000
        gamma_col = args.gamma if args.gamma_col is None else args.gamma_col
        row_W = _build_knn_graph(X, args.n_neighbors, bandwidth)
        col_W = _build_knn_graph(X.T, args.n_neighbors, bandwidth)
        result = solve_biclustering(
            X,
            row_weights=row_W,
            column_weights=col_W,
            gamma_row=args.gamma,
            gamma_col=gamma_col,
            tol=args.tol,
            max_iter=max_iter,
            store_history=False,
        )
    else:
        raise ValueError(f"Unknown model {model!r}")

    labels = _centroid_labels(result.centers, args.cluster_tol)
    n_clusters = int(labels.max()) + 1
    cluster_sizes = np.bincount(labels, minlength=n_clusters).tolist()

    result_dict = result_to_dict(result, include_arrays=False)
    payload = {
        "model": model,
        "loss": loss,
        "solver": chosen_solver,
        "penalty": args.penalty,
        "gamma": float(args.gamma),
        "graph": graph_mode,
        "input_shape": [int(n_samples), int(n_features)],
        "status_code": result.status_code.value,
        "converged": bool(result.converged),
        "n_clusters": n_clusters,
        "cluster_sizes": cluster_sizes,
        "labels": labels.tolist(),
        "result": result_dict,
    }
    if model == "biclustering":
        col_labels = _centroid_labels(result.centers.T, args.cluster_tol)
        payload["n_column_clusters"] = int(col_labels.max()) + 1
        payload["column_labels"] = col_labels.tolist()
    if screening_payload is not None:
        payload["screening"] = screening_payload

    if args.output:
        _save_output(args.output, payload, result.centers, labels)

    if args.json:
        _emit_json(payload)
    else:
        print(result.summary())
        print(
            f"model={model} loss={loss} solver={chosen_solver} penalty={args.penalty} "
            f"gamma={args.gamma:g} n_clusters={n_clusters}"
        )
        if screening_payload is not None:
            if "n_screened_unfused" in screening_payload:
                print(
                    f"screening: {screening_payload['n_screened_unfused']}/"
                    f"{screening_payload['n_edges']} edges certified unfused "
                    f"({100.0 * screening_payload['screened_fraction']:.1f}%)"
                )
            elif "n_screened_zero" in screening_payload:
                print(
                    f"screening: {screening_payload['n_screened_zero']}/"
                    f"{screening_payload['n_features']} features certified zero"
                )
        if args.output:
            print(f"Saved output to {args.output}")
    return 0


def _parse_gammas(text):
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("--gammas must contain at least one nonnegative float")
    gammas = []
    for part in parts:
        val = float(part)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid gamma value {part!r}: must be finite and nonnegative")
        gammas.append(val)
    return gammas


def _cmd_path(args):
    X = load_array(args.input_path)
    if not np.isfinite(X).all():
        raise ValueError("Path fitting requires finite input data")
    gammas = _parse_gammas(args.gammas)
    bandwidth = _parse_bandwidth(args.bandwidth)
    chosen_solver = (
        ("ssnal" if args.penalty == "l2" else "admm")
        if args.solver == "auto"
        else args.solver
    )
    if chosen_solver not in ("ssnal", "admm", "ama", "fama"):
        raise ValueError(f"Solver {chosen_solver!r} is not supported for path")
    max_iter = args.max_iter if args.max_iter is not None else (200 if chosen_solver == "ssnal" else 5000)

    W = _build_knn_graph(X, args.n_neighbors, bandwidth)
    problem = ConvexClusteringProblem(X, weights=W)
    stream = problem.iter_path(
        gammas,
        penalty=args.penalty,
        solver=chosen_solver,
        tol=args.tol,
        max_iter=max_iter,
        store_history=False,
    )

    entries = []
    for gamma, summary in zip(gammas, iter_path_summaries(stream, cluster_tol=args.cluster_tol)):
        entries.append(
            {
                "gamma": float(gamma),
                "n_clusters": int(summary["n_clusters"]),
                "converged": bool(summary["converged"]),
                "n_iter": int(summary["n_iter"]),
                "objective": float(summary["objective"]),
                "dual_objective": float(summary["dual_objective"]),
                "gap": float(summary["gap"]),
                "relative_gap": float(summary["relative_gap"]),
                "kkt_residual": float(summary["kkt_residual"]),
                "center_error_bound": float(summary["center_error_bound"]),
                "n_merges": len(summary["merges"]),
                "n_splits": len(summary["splits"]),
            }
        )

    payload = {
        "input_shape": [int(X.shape[0]), int(X.shape[1])],
        "solver": chosen_solver,
        "penalty": args.penalty,
        "n_edges": int(problem.n_edges),
        "path": entries,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Path ({X.shape[0]}x{X.shape[1]}, {problem.n_edges} edges, "
            f"solver={chosen_solver}, penalty={args.penalty}):"
        )
        print(
            f"{'gamma':>10s} {'clusters':>8s} {'conv':>5s} {'iter':>5s} "
            f"{'rel_gap':>10s} {'kkt':>10s} {'err_bound':>10s}"
        )
        for row in entries:
            print(
                f"{row['gamma']:10.4g} {row['n_clusters']:8d} "
                f"{str(row['converged']):>5s} {row['n_iter']:5d} "
                f"{row['relative_gap']:10.2e} {row['kkt_residual']:10.2e} "
                f"{row['center_error_bound']:10.2e}"
            )
    return 0


def _inspect_formal_directory():
    """Inspect Lean 4 formalization files if present alongside the repository."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parents[1] / "formal" / "SsnalClustFormal",
        Path.cwd() / "formal" / "SsnalClustFormal",
    ]
    for formal_dir in candidates:
        if formal_dir.is_dir():
            lean_files = sorted(formal_dir.glob("*.lean"))
            if lean_files:
                theorems = 0
                sorrys = 0
                for lean_file in lean_files:
                    content = lean_file.read_text(encoding="utf-8")
                    theorems += len(re.findall(r"^(?:theorem|lemma)\s+", content, flags=re.MULTILINE))
                    sorrys += len(re.findall(r"\bsorry\b", content))
                return {
                    "present_in_workspace": True,
                    "path": str(formal_dir),
                    "module_count": len(lean_files),
                    "modules": [f.name for f in lean_files],
                    "theorem_count": theorems,
                    "sorry_count": sorrys,
                }
    fv = describe_capabilities()["formal_verification"]
    return {
        "present_in_workspace": False,
        "path": None,
        "module_count": fv["module_count"],
        "modules": [m["name"] for m in fv["modules"]],
        "theorem_count": fv["theorem_count"],
        "sorry_count": fv["sorry_count"],
    }


def _cmd_doctor(args):
    formal_info = _inspect_formal_directory()
    solvers = [spec["name"] for spec in list_solvers()]
    payload = {
        "package": "ssnalclust",
        "version": PACKAGE_VERSION,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "available_solvers": solvers,
        "formal_verification": formal_info,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(f"ssnalclust {payload['version']}")
        print(f"Python:       {payload['python_version']} ({payload['platform']})")
        print(
            f"Dependencies: numpy={np.__version__}, scipy={scipy.__version__}, "
            f"scikit-learn={sklearn.__version__}"
        )
        print(f"Solvers:      {', '.join(solvers)}")
        print(
            f"Lean 4:       {formal_info['module_count']} modules, "
            f"{formal_info['theorem_count']} theorems/lemmas, "
            f"{formal_info['sorry_count']} sorrys "
            f"({'workspace' if formal_info['present_in_workspace'] else 'metadata'})"
        )
    return 0


def build_parser():
    """Construct the top-level ``argparse.ArgumentParser`` for ``ssnalclust``."""
    parser = argparse.ArgumentParser(
        prog="ssnalclust",
        description="Convex clustering with certified solvers and machine-readable diagnostics.",
    )
    parser.add_argument("--version", action="version", version=f"ssnalclust {PACKAGE_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # capabilities
    cap_parser = subparsers.add_parser(
        "capabilities",
        help="Show supported models, solvers, penalties, losses, certificates, and proofs.",
    )
    cap_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    cap_parser.set_defaults(handler=_cmd_capabilities)

    # fit
    fit_parser = subparsers.add_parser(
        "fit",
        help="Fit a convex clustering model to a 2D .csv, .npy, .npz, or .json dataset.",
    )
    fit_parser.add_argument("input_path", help="Path to 2D dataset (.csv, .tsv, .npy, .npz, .json).")
    fit_parser.add_argument("--gamma", type=float, required=True, help="Nonnegative fusion strength.")
    fit_parser.add_argument(
        "--model",
        choices=["complete", "missing", "generalized", "sparse", "biclustering"],
        default=None,
        help="Model family (default: complete, or generalized if non-squared --loss is set).",
    )
    fit_parser.add_argument(
        "--loss",
        choices=["squared", "huber", "logistic", "poisson"],
        default=None,
        help="Fidelity loss (default: squared, or huber for --model generalized).",
    )
    fit_parser.add_argument(
        "--solver",
        choices=["auto", "ssnal", "admm", "ama", "fama", "pdhg"],
        default="auto",
        help="Optimization algorithm (default: auto).",
    )
    fit_parser.add_argument(
        "--penalty",
        choices=["l2", "l1", "linf"],
        default="l2",
        help="Edge fusion norm (default: l2).",
    )
    fit_parser.add_argument(
        "--n-neighbors",
        type=int,
        default=10,
        help="Number of kNN neighbors for graph construction (default: 10).",
    )
    fit_parser.add_argument(
        "--bandwidth",
        default="median",
        help="Gaussian bandwidth: 'median' or positive float (default: median).",
    )
    fit_parser.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="Convergence tolerance on relative gap and KKT residual (default: 1e-6).",
    )
    fit_parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Maximum outer solver iterations.",
    )
    fit_parser.add_argument(
        "--cluster-tol",
        type=float,
        default=1e-4,
        help="Euclidean centroid threshold for transitive cluster labels (default: 1e-4).",
    )
    fit_parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Feature sparsity strength for --model sparse (default: 1.0).",
    )
    fit_parser.add_argument(
        "--gamma-col",
        type=float,
        default=None,
        help="Column fusion strength for --model biclustering (default: --gamma).",
    )
    fit_parser.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
        help="Huber threshold for --loss huber (default: 1.0).",
    )
    fit_parser.add_argument(
        "--screen",
        action="store_true",
        help="Include safe gap screening statistics (complete and sparse models).",
    )
    fit_parser.add_argument(
        "--output",
        default=None,
        help="Optional output path (.json, .npz, or .csv).",
    )
    fit_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    fit_parser.set_defaults(handler=_cmd_fit)

    # path
    path_parser = subparsers.add_parser(
        "path",
        help="Stream a warm-started convex clustering path across multiple gamma values.",
    )
    path_parser.add_argument("input_path", help="Path to 2D dataset (.csv, .tsv, .npy, .npz, .json).")
    path_parser.add_argument(
        "--gammas",
        required=True,
        help="Comma-separated list of nonnegative fusion strengths, e.g. 0.1,0.5,1.0.",
    )
    path_parser.add_argument(
        "--solver",
        choices=["auto", "ssnal", "admm", "ama", "fama"],
        default="auto",
        help="Optimization algorithm (default: auto).",
    )
    path_parser.add_argument(
        "--penalty",
        choices=["l2", "l1", "linf"],
        default="l2",
        help="Edge fusion norm (default: l2).",
    )
    path_parser.add_argument(
        "--n-neighbors",
        type=int,
        default=10,
        help="Number of kNN neighbors for graph construction (default: 10).",
    )
    path_parser.add_argument(
        "--bandwidth",
        default="median",
        help="Gaussian bandwidth: 'median' or positive float (default: median).",
    )
    path_parser.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="Convergence tolerance (default: 1e-6).",
    )
    path_parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Maximum outer solver iterations per gamma.",
    )
    path_parser.add_argument(
        "--cluster-tol",
        type=float,
        default=1e-4,
        help="Euclidean centroid threshold for transitive cluster labels (default: 1e-4).",
    )
    path_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    path_parser.set_defaults(handler=_cmd_path)

    # doctor
    doc_parser = subparsers.add_parser(
        "doctor",
        help="Report package version, dependency versions, Lean 4 formalization, and solvers.",
    )
    doc_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    doc_parser.set_defaults(handler=_cmd_doctor)

    return parser


def main(argv=None):
    """CLI entrypoint for ``ssnalclust``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError, FloatingPointError) as exc:
        if getattr(args, "json", False):
            _emit_json({"error": str(exc), "status_code": "failed"})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
