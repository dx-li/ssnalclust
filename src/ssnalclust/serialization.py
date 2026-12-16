"""Structured status codes, compact summaries, and JSON serialization for results."""

import json
import math
from enum import Enum

import numpy as np

from .prox import frobenius_norm


class StatusCode(str, Enum):
    """Machine-readable termination status for optimization and selection results."""

    CONVERGED = "converged"
    STAGNATED = "stagnated"
    MAX_ITER = "max_iter"
    PRECISION_LIMIT = "precision_limit"
    FAILED = "failed"


def infer_status_code(result):
    """Infer a :class:`StatusCode` from any ``ssnalclust`` optimization or selection result."""
    if hasattr(result, "best_result") and hasattr(result, "results"):
        best = result.best_result
        if getattr(best, "converged", False) and all(
            getattr(item, "converged", False) for item in result.results
        ):
            return StatusCode.CONVERGED
        if not getattr(best, "converged", False):
            return infer_status_code(best)
        return StatusCode.FAILED

    if getattr(result, "converged", False):
        return StatusCode.CONVERGED

    message = str(getattr(result, "message", "") or "").lower()
    if "stagnat" in message:
        return StatusCode.STAGNATED
    if "input scale" in message or "rescale" in message or "precision" in message:
        return StatusCode.PRECISION_LIMIT
    if "maximum iterations" in message or "max_iter" in message:
        return StatusCode.MAX_ITER

    objective = getattr(result, "objective", float("nan"))
    kkt = getattr(result, "kkt_residual", float("nan"))
    if not (math.isfinite(objective) and math.isfinite(kkt)):
        return StatusCode.FAILED
    if getattr(result, "n_iter", 0) > 0:
        return StatusCode.MAX_ITER
    return StatusCode.FAILED


def _summarize_array(array):
    """Return a compact shape/norm descriptor for a NumPy array."""
    arr = np.asarray(array)
    info = {
        "shape": [int(dim) for dim in arr.shape],
        "dtype": str(arr.dtype),
        "size": int(arr.size),
    }
    if arr.size == 0:
        return info
    if arr.dtype.kind == "b":
        n_true = int(np.count_nonzero(arr))
        info["n_true"] = n_true
        info["fraction_true"] = float(n_true / arr.size)
        return info
    if arr.dtype.kind in ("f", "i", "u"):
        arr_f = arr.astype(float, copy=False)
        finite = np.isfinite(arr_f)
        n_nonfinite = int(arr_f.size - np.count_nonzero(finite))
        if n_nonfinite:
            info["n_nonfinite"] = n_nonfinite
        if np.any(finite):
            vals = arr_f[finite]
            info["l2_norm"] = float(frobenius_norm(vals))
            info["min"] = float(np.min(vals))
            info["max"] = float(np.max(vals))
    return info


def _encode_array(array, include_arrays):
    if array is None:
        return None
    if include_arrays:
        return np.asarray(array).tolist()
    return _summarize_array(array)


def _json_sanitize(value):
    """Recursively convert values into strict RFC 8259 JSON-compatible Python objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(item) for item in value]
    return str(value)


def _fmt_float(value):
    if value is None:
        return "none"
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(fval):
        return str(fval)
    return f"{fval:.3e}"


def result_to_dict(result, include_arrays=False):
    """Serialize any ``ssnalclust`` result object to a JSON-friendly dictionary.

    Parameters
    ----------
    result : SolverResult, MissingResult, GeneralizedResult, StructuredResult, SelectionResult, EdgeScreeningResult, or FeatureScreeningResult
        Result instance to serialize.
    include_arrays : bool, default=False
        When ``False``, NumPy arrays are replaced by compact shape/norm
        descriptors and iteration histories are summarized by length so output
        stays compact for logs and agent context windows. When ``True``, full
        arrays (as nested Python lists) and full histories are included.

    Returns
    -------
    dict
        Structured dictionary representation of ``result``.
    """
    cls_name = type(result).__name__

    if cls_name == "SolverResult":
        data = {
            "type": cls_name,
            "status_code": result.status_code.value,
            "converged": bool(result.converged),
            "n_iter": int(result.n_iter),
            "objective": float(result.objective),
            "dual_objective": float(result.dual_objective),
            "gap": float(result.gap),
            "relative_gap": float(result.relative_gap),
            "kkt_residual": float(result.kkt_residual),
            "strong_convexity": float(result.strong_convexity),
            "center_error_bound": float(result.center_error_bound),
            "message": str(result.message),
            "history_length": len(result.history),
            "centers": _encode_array(result.centers, include_arrays),
            "dual": _encode_array(result.dual, include_arrays),
        }
        if include_arrays:
            data["history"] = [dict(item) for item in result.history]
        return data

    if cls_name == "MissingResult":
        data = {
            "type": cls_name,
            "status_code": result.status_code.value,
            "converged": bool(result.converged),
            "n_iter": int(result.n_iter),
            "objective": float(result.objective),
            "dual_objective": float(result.dual_objective),
            "gap": float(result.gap),
            "relative_gap": float(result.relative_gap),
            "kkt_residual": float(result.kkt_residual),
            "certificate_model": str(result.certificate_model),
            "history_length": len(result.history),
            "centers": _encode_array(result.centers, include_arrays),
            "dual": _encode_array(result.dual, include_arrays),
        }
        if include_arrays:
            data["history"] = [dict(item) for item in result.history]
        return data

    if cls_name == "GeneralizedResult":
        data = {
            "type": cls_name,
            "status_code": result.status_code.value,
            "converged": bool(result.converged),
            "n_iter": int(result.n_iter),
            "objective": float(result.objective),
            "dual_objective": float(result.dual_objective),
            "gap": float(result.gap),
            "relative_gap": float(result.relative_gap),
            "kkt_residual": float(result.kkt_residual),
            "dual_scale": float(result.dual_scale),
            "history_length": len(result.history),
            "centers": _encode_array(result.centers, include_arrays),
            "fitted_means": _encode_array(result.fitted_means, include_arrays),
            "dual": _encode_array(result.dual, include_arrays),
        }
        if include_arrays:
            data["history"] = [dict(item) for item in result.history]
        return data

    if cls_name == "StructuredResult":
        data = {
            "type": cls_name,
            "status_code": result.status_code.value,
            "converged": bool(result.converged),
            "n_iter": int(result.n_iter),
            "objective": float(result.objective),
            "dual_objective": float(result.dual_objective),
            "gap": float(result.gap),
            "relative_gap": float(result.relative_gap),
            "kkt_residual": float(result.kkt_residual),
            "center_error_bound": float(result.center_error_bound),
            "history_length": len(result.history),
            "centers": _encode_array(result.centers, include_arrays),
            "duals": {
                str(name): _encode_array(arr, include_arrays)
                for name, arr in result.duals.items()
            },
            "offset": _encode_array(result.offset, include_arrays),
            "feature_norms": _encode_array(result.feature_norms, include_arrays),
        }
        if include_arrays:
            data["history"] = [dict(item) for item in result.history]
        return data

    if cls_name == "SelectionResult":
        val_errors = np.asarray(result.validation_errors, dtype=float)
        best_idx = int(np.argmin(val_errors)) if val_errors.size else 0
        best_err = float(val_errors[best_idx]) if val_errors.size else float("nan")
        return {
            "type": cls_name,
            "status_code": result.status_code.value,
            "best_gamma": float(result.best_gamma),
            "best_validation_error": best_err,
            "n_candidates": int(len(result.results)),
            "gammas": _encode_array(result.gammas, include_arrays),
            "validation_errors": _encode_array(result.validation_errors, include_arrays),
            "training_mask": _encode_array(result.training_mask, include_arrays),
            "validation_mask": _encode_array(result.validation_mask, include_arrays),
            "best_result": result_to_dict(result.best_result, include_arrays=include_arrays),
            "results": [
                result_to_dict(item, include_arrays=include_arrays) for item in result.results
            ],
        }

    if cls_name == "EdgeScreeningResult":
        return {
            "type": cls_name,
            "n_edges": int(result.n_edges),
            "n_screened_unfused": int(result.n_screened_unfused),
            "screened_fraction": float(result.screened_fraction),
            "radius": float(result.radius),
            "edge_threshold": float(result.edge_threshold),
            "strictly_unfused_mask": _encode_array(
                result.strictly_unfused_mask, include_arrays
            ),
            "edge_norms": _encode_array(result.edge_norms, include_arrays),
        }

    if cls_name == "FeatureScreeningResult":
        return {
            "type": cls_name,
            "n_features": int(result.n_features),
            "n_screened_zero": int(result.n_screened_zero),
            "n_screened_nonzero": int(result.n_screened_nonzero),
            "screened_zero_fraction": float(result.screened_zero_fraction),
            "radius": float(result.radius),
            "strictly_zero_mask": _encode_array(result.strictly_zero_mask, include_arrays),
            "strictly_nonzero_mask": _encode_array(
                result.strictly_nonzero_mask, include_arrays
            ),
            "feature_norms": _encode_array(result.feature_norms, include_arrays),
            "centered_data_norms": _encode_array(
                result.centered_data_norms, include_arrays
            ),
            "feature_norm_upper_bounds": _encode_array(
                result.feature_norm_upper_bounds, include_arrays
            ),
        }

    raise TypeError(f"Unsupported result type for serialization: {cls_name}")


def result_to_json(result, include_arrays=False, indent=None):
    """Serialize any ``ssnalclust`` result object to a strict JSON string.

    Non-finite floating-point values (such as ``NaN``) are emitted as ``null``
    so the output is always valid RFC 8259 JSON.
    """
    payload = _json_sanitize(result_to_dict(result, include_arrays=include_arrays))
    return json.dumps(payload, indent=indent, allow_nan=False)


def format_result_summary(result):
    """Return a concise one-line human- and agent-readable summary string."""
    cls_name = type(result).__name__

    if cls_name == "SolverResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"SolverResult[{result.status_code.value}]: shape={shape}, "
            f"n_iter={result.n_iter}, obj={_fmt_float(result.objective)}, "
            f"rel_gap={_fmt_float(result.relative_gap)}, "
            f"kkt={_fmt_float(result.kkt_residual)}, "
            f"err_bound={_fmt_float(result.center_error_bound)}"
        )

    if cls_name == "MissingResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"MissingResult[{result.status_code.value}]: shape={shape}, "
            f"n_iter={result.n_iter}, obj={_fmt_float(result.objective)}, "
            f"rel_gap={_fmt_float(result.relative_gap)}, "
            f"kkt={_fmt_float(result.kkt_residual)}, "
            f"cert={result.certificate_model}"
        )

    if cls_name == "GeneralizedResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"GeneralizedResult[{result.status_code.value}]: shape={shape}, "
            f"n_iter={result.n_iter}, obj={_fmt_float(result.objective)}, "
            f"rel_gap={_fmt_float(result.relative_gap)}, "
            f"kkt={_fmt_float(result.kkt_residual)}, "
            f"dual_scale={_fmt_float(result.dual_scale)}"
        )

    if cls_name == "StructuredResult":
        shape = tuple(np.asarray(result.centers).shape)
        terms = ",".join(sorted(str(k) for k in result.duals))
        return (
            f"StructuredResult[{result.status_code.value}]: shape={shape}, "
            f"terms=({terms}), n_iter={result.n_iter}, "
            f"obj={_fmt_float(result.objective)}, "
            f"rel_gap={_fmt_float(result.relative_gap)}, "
            f"kkt={_fmt_float(result.kkt_residual)}, "
            f"err_bound={_fmt_float(result.center_error_bound)}"
        )

    if cls_name == "SelectionResult":
        val_errors = np.asarray(result.validation_errors, dtype=float)
        best_err = float(np.min(val_errors)) if val_errors.size else float("nan")
        return (
            f"SelectionResult[{result.status_code.value}]: "
            f"n_candidates={len(result.results)}, "
            f"best_gamma={_fmt_float(result.best_gamma)}, "
            f"best_val_mse={_fmt_float(best_err)}"
        )

    if cls_name == "EdgeScreeningResult":
        return (
            f"EdgeScreeningResult: screened={result.n_screened_unfused}/{result.n_edges} "
            f"({100.0 * result.screened_fraction:.1f}%), "
            f"radius={_fmt_float(result.radius)}, "
            f"threshold={_fmt_float(result.edge_threshold)}"
        )

    if cls_name == "FeatureScreeningResult":
        return (
            f"FeatureScreeningResult: zero={result.n_screened_zero}/{result.n_features} "
            f"({100.0 * result.screened_zero_fraction:.1f}%), "
            f"nonzero={result.n_screened_nonzero}/{result.n_features}, "
            f"radius={_fmt_float(result.radius)}"
        )

    raise TypeError(f"Unsupported result type for summary: {cls_name}")


def format_result_repr(result):
    """Return a compact ``__repr__`` without dumping raw array buffers."""
    cls_name = type(result).__name__

    if cls_name == "SolverResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"SolverResult(status={result.status_code.value!r}, centers={shape}, "
            f"n_iter={result.n_iter}, objective={_fmt_float(result.objective)}, "
            f"relative_gap={_fmt_float(result.relative_gap)}, "
            f"kkt_residual={_fmt_float(result.kkt_residual)})"
        )

    if cls_name == "MissingResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"MissingResult(status={result.status_code.value!r}, centers={shape}, "
            f"n_iter={result.n_iter}, objective={_fmt_float(result.objective)}, "
            f"relative_gap={_fmt_float(result.relative_gap)}, "
            f"kkt_residual={_fmt_float(result.kkt_residual)})"
        )

    if cls_name == "GeneralizedResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"GeneralizedResult(status={result.status_code.value!r}, centers={shape}, "
            f"n_iter={result.n_iter}, objective={_fmt_float(result.objective)}, "
            f"relative_gap={_fmt_float(result.relative_gap)}, "
            f"kkt_residual={_fmt_float(result.kkt_residual)})"
        )

    if cls_name == "StructuredResult":
        shape = tuple(np.asarray(result.centers).shape)
        return (
            f"StructuredResult(status={result.status_code.value!r}, centers={shape}, "
            f"n_iter={result.n_iter}, objective={_fmt_float(result.objective)}, "
            f"relative_gap={_fmt_float(result.relative_gap)}, "
            f"kkt_residual={_fmt_float(result.kkt_residual)})"
        )

    if cls_name == "SelectionResult":
        return (
            f"SelectionResult(status={result.status_code.value!r}, "
            f"best_gamma={_fmt_float(result.best_gamma)}, "
            f"n_candidates={len(result.results)})"
        )

    if cls_name == "EdgeScreeningResult":
        return (
            f"EdgeScreeningResult(screened={result.n_screened_unfused}/{result.n_edges}, "
            f"radius={_fmt_float(result.radius)})"
        )

    if cls_name == "FeatureScreeningResult":
        return (
            f"FeatureScreeningResult(zero={result.n_screened_zero}/{result.n_features}, "
            f"nonzero={result.n_screened_nonzero}/{result.n_features}, "
            f"radius={_fmt_float(result.radius)})"
        )

    raise TypeError(f"Unsupported result type for repr: {cls_name}")


class _ResultMixin:
    """Shared serialization, summary, and compact repr methods for result types."""

    def to_dict(self, include_arrays=False):
        """Return a structured dictionary representation of this result."""
        return result_to_dict(self, include_arrays=include_arrays)

    def to_json(self, include_arrays=False, indent=None):
        """Return a strict JSON string representation of this result."""
        return result_to_json(self, include_arrays=include_arrays, indent=indent)

    def summary(self):
        """Return a concise single-line diagnostic summary."""
        return format_result_summary(self)

    def __repr__(self):
        return format_result_repr(self)


class _StatusResultMixin(_ResultMixin):
    """Shared status code and serialization mixin for optimization/selection results."""

    @property
    def status_code(self):
        """Machine-readable :class:`StatusCode` for this result."""
        return infer_status_code(self)
