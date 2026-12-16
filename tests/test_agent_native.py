"""Tests for agent-native discovery, result serialization, status codes, and CLI."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ssnalclust import (
    ConvexClusteringProblem,
    SolverResult,
    StatusCode,
    describe_capabilities,
    k_neighbors_graph,
    list_solvers,
    result_to_dict,
    result_to_json,
    safe_screen_edges,
    safe_screen_features,
    select_gamma,
    solve,
    solve_biclustering,
    solve_generalized,
    solve_missing,
    solve_sparse,
)
from ssnalclust.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def _two_blob_data():
    rng = np.random.default_rng(7)
    a = rng.normal(loc=0.0, scale=0.1, size=(6, 3))
    b = rng.normal(loc=5.0, scale=0.1, size=(6, 3))
    return np.vstack([a, b])


class TestCapabilityRegistry:
    def test_describe_capabilities_structure_and_json(self):
        caps = describe_capabilities()
        encoded = json.dumps(caps, allow_nan=False)
        decoded = json.loads(encoded)
        assert decoded["package"] == "ssnalclust"
        assert set(decoded["models"]) == {
            "complete",
            "missing",
            "generalized",
            "sparse",
            "biclustering",
        }
        assert {s["name"] for s in decoded["solvers"]} == {
            "ssnal",
            "admm",
            "ama",
            "fama",
            "pdhg",
        }
        assert set(decoded["penalties"]) == {"l1", "l2", "linf"}
        assert set(decoded["losses"]) == {"squared", "huber", "logistic", "poisson"}
        assert decoded["formal_verification"]["module_count"] == 4
        assert decoded["formal_verification"]["sorry_count"] == 0
        assert decoded["formal_verification"]["theorem_count"] >= 25

        # Mutating the returned copy must not leak into future calls.
        caps["models"].clear()
        assert len(describe_capabilities()["models"]) == 5

    def test_list_solvers_filtering(self):
        all_names = [s["name"] for s in list_solvers()]
        assert all_names == ["ssnal", "admm", "ama", "fama", "pdhg"]

        complete = {s["name"] for s in list_solvers(model="complete")}
        assert complete == {"ssnal", "admm", "ama", "fama"}

        complete_l1 = {s["name"] for s in list_solvers(model="complete", penalty="l1")}
        assert complete_l1 == {"admm", "ama", "fama"}

        gen_l2 = {s["name"] for s in list_solvers(model="generalized", penalty="l2")}
        assert gen_l2 == {"ssnal", "pdhg"}

        assert list_solvers(model="sparse", penalty="l1") == []
        assert [s["name"] for s in list_solvers(model="sparse", penalty="l2")] == ["pdhg"]
        assert [s["name"] for s in list_solvers(model="missing", penalty="linf")] == ["pdhg"]
        assert list_solvers(model="nonexistent") == []


class TestResultSerializationAndStatus:
    def test_solver_result_status_codes_and_serialization(self):
        X = _two_blob_data()
        W = k_neighbors_graph(X, n_neighbors=4, bandwidth="median")
        res = solve(X, weights=W, gamma=0.5, tol=1e-7)
        assert res.status_code == StatusCode.CONVERGED
        assert res.status_code == "converged"

        d_compact = res.to_dict(include_arrays=False)
        assert d_compact == result_to_dict(res, include_arrays=False)
        assert d_compact["type"] == "SolverResult"
        assert d_compact["status_code"] == "converged"
        assert d_compact["centers"]["shape"] == list(X.shape)
        assert "l2_norm" in d_compact["centers"]
        assert "history" not in d_compact
        assert d_compact["history_length"] == len(res.history)

        d_full = res.to_dict(include_arrays=True)
        assert isinstance(d_full["centers"], list)
        assert len(d_full["centers"]) == len(X)
        assert len(d_full["history"]) == len(res.history)

        parsed = json.loads(res.to_json(include_arrays=False))
        assert parsed["status_code"] == "converged"
        assert json.loads(result_to_json(res)) == parsed

        assert "SolverResult[converged]" in res.summary()
        assert len(repr(res)) < 250
        assert "centers=(12, 3)" in repr(res)

        # Unconverged / non-converged status code mapping
        max_iter_res = solve(X, weights=W, gamma=0.5, solver="ama", tol=1e-14, max_iter=1)
        assert max_iter_res.status_code == StatusCode.MAX_ITER

        stag = SolverResult(
            centers=X,
            dual=np.zeros((1, X.shape[1])),
            objective=1.0,
            dual_objective=0.5,
            gap=0.5,
            relative_gap=0.2,
            kkt_residual=0.2,
            n_iter=5,
            converged=False,
            history=[],
            message="Stopped due to stagnation; SSNAL made no further progress",
        )
        assert stag.status_code == StatusCode.STAGNATED

        prec = SolverResult(
            centers=X,
            dual=np.zeros((1, X.shape[1])),
            objective=1.0,
            dual_objective=0.5,
            gap=0.5,
            relative_gap=0.2,
            kkt_residual=0.2,
            n_iter=5,
            converged=False,
            history=[],
            message="Returned centers cannot meet tolerance at input scale; center or rescale X",
        )
        assert prec.status_code == StatusCode.PRECISION_LIMIT

        failed = SolverResult(
            centers=X,
            dual=np.zeros((1, X.shape[1])),
            objective=float("nan"),
            dual_objective=float("nan"),
            gap=float("nan"),
            relative_gap=float("nan"),
            kkt_residual=float("nan"),
            n_iter=0,
            converged=False,
            history=[],
            message="Numerical failure",
        )
        assert failed.status_code == StatusCode.FAILED
        # NaNs must serialize cleanly to null in strict JSON
        parsed_failed = json.loads(failed.to_json())
        assert parsed_failed["objective"] is None
        assert parsed_failed["status_code"] == "failed"

    def test_all_result_classes_serialize_and_summarize(self):
        X = _two_blob_data()
        W = k_neighbors_graph(X, n_neighbors=4, bandwidth="median")
        W_complete = np.ones((len(X), len(X))) - np.eye(len(X))

        # MissingResult
        X_miss = X.copy()
        X_miss[0, 0] = np.nan
        X_miss[7, 2] = np.nan
        miss_res = solve_missing(X_miss, weights=W_complete, gamma=0.2, tol=1e-5)
        assert miss_res.status_code == StatusCode.CONVERGED
        assert miss_res.to_dict()["type"] == "MissingResult"
        assert json.loads(miss_res.to_json())["certificate_model"] == "observed_range_box"
        assert "MissingResult[converged]" in miss_res.summary()
        assert len(repr(miss_res)) < 250

        # GeneralizedResult
        gen_res = solve_generalized(X, weights=W, gamma=0.2, loss="huber", tol=1e-6)
        assert gen_res.status_code == StatusCode.CONVERGED
        gen_dict = gen_res.to_dict()
        assert gen_dict["type"] == "GeneralizedResult"
        assert gen_dict["fitted_means"]["shape"] == list(X.shape)
        assert json.loads(gen_res.to_json())["converged"] is True
        assert "GeneralizedResult[converged]" in gen_res.summary()
        assert len(repr(gen_res)) < 250

        # StructuredResult (sparse & biclustering)
        sp_res = solve_sparse(X, weights=W, gamma=0.2, alpha=0.5, tol=1e-5)
        assert sp_res.status_code == StatusCode.CONVERGED
        sp_dict = sp_res.to_dict()
        assert sp_dict["type"] == "StructuredResult"
        assert "row" in sp_dict["duals"] and "feature" in sp_dict["duals"]
        assert sp_dict["offset"]["shape"] == [1, X.shape[1]] or sp_dict["offset"]["shape"] == [X.shape[1]]
        assert json.loads(sp_res.to_json())["status_code"] == "converged"
        assert "StructuredResult[converged]" in sp_res.summary()
        assert len(repr(sp_res)) < 250

        bi_res = solve_biclustering(X, row_weights=W, gamma_row=0.2, gamma_col=0.2, tol=1e-5)
        assert bi_res.status_code == StatusCode.CONVERGED
        bi_dict = bi_res.to_dict()
        assert bi_dict["offset"] is None
        assert json.loads(bi_res.to_json())["status_code"] == "converged"

        # SelectionResult
        sel_res = select_gamma(
            X_miss,
            gammas=[0.1, 0.5],
            weights=W_complete,
            validation_fraction=0.15,
            random_state=0,
            tol=1e-5,
        )
        assert sel_res.status_code == StatusCode.CONVERGED
        sel_dict = sel_res.to_dict()
        assert sel_dict["type"] == "SelectionResult"
        assert sel_dict["n_candidates"] == 2
        assert sel_dict["best_result"]["type"] == "MissingResult"
        assert json.loads(sel_res.to_json())["best_gamma"] == sel_res.best_gamma
        assert "SelectionResult[converged]" in sel_res.summary()
        assert len(repr(sel_res)) < 250

        # EdgeScreeningResult
        problem = ConvexClusteringProblem(X, weights=W)
        sol_res = problem.solve(gamma=0.2, tol=1e-8)
        edge_scr = safe_screen_edges(problem, sol_res)
        edge_dict = edge_scr.to_dict()
        assert edge_dict["type"] == "EdgeScreeningResult"
        assert edge_dict["strictly_unfused_mask"]["dtype"] == "bool"
        assert json.loads(edge_scr.to_json())["n_edges"] == problem.n_edges
        assert "EdgeScreeningResult:" in edge_scr.summary()
        assert len(repr(edge_scr)) < 200

        # FeatureScreeningResult
        feat_scr = safe_screen_features(X, sp_res, alpha=0.5)
        feat_dict = feat_scr.to_dict()
        assert feat_dict["type"] == "FeatureScreeningResult"
        assert json.loads(feat_scr.to_json())["n_features"] == X.shape[1]
        assert "FeatureScreeningResult:" in feat_scr.summary()
        assert len(repr(feat_scr)) < 200

    def test_unsupported_type_raises_type_error(self):
        with pytest.raises(TypeError):
            result_to_dict({"not": "a result"})


class TestCLI:
    def test_capabilities_and_doctor_commands(self, capsys):
        assert cli_main(["capabilities", "--json"]) == 0
        caps = json.loads(capsys.readouterr().out)
        assert "complete" in caps["models"]

        assert cli_main(["capabilities"]) == 0
        text = capsys.readouterr().out
        assert "Formal verification:" in text

        assert cli_main(["doctor", "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["package"] == "ssnalclust"
        assert set(doc["dependencies"]) == {"numpy", "scipy", "scikit-learn"}
        assert doc["formal_verification"]["module_count"] == 4
        assert doc["formal_verification"]["sorry_count"] == 0
        assert "ssnal" in doc["available_solvers"]

        assert cli_main(["doctor"]) == 0
        assert "Lean 4:" in capsys.readouterr().out

    def test_fit_csv_with_header_and_screening(self, tmp_path, capsys):
        X = _two_blob_data()
        csv_path = tmp_path / "blobs.csv"
        lines = ["f1,f2,f3"] + [",".join(f"{v:.6f}" for v in row) for row in X]
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_json = tmp_path / "fit_out.json"

        rc = cli_main(
            [
                "fit",
                str(csv_path),
                "--gamma",
                "0.05",
                "--n-neighbors",
                "6",
                "--bandwidth",
                "4.0",
                "--screen",
                "--output",
                str(out_json),
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status_code"] == "converged"
        assert payload["converged"] is True
        assert payload["model"] == "complete"
        assert payload["solver"] == "ssnal"
        assert payload["n_clusters"] >= 2
        assert payload["result"]["relative_gap"] <= 1e-6
        assert "screening" in payload
        assert payload["screening"]["n_screened_unfused"] > 0
        assert out_json.exists()
        assert json.loads(out_json.read_text(encoding="utf-8"))["n_clusters"] == payload["n_clusters"]

    def test_fit_npy_missing_generalized_sparse_biclustering(self, tmp_path, capsys):
        X = _two_blob_data()
        npy_path = tmp_path / "blobs.npy"
        np.save(npy_path, X)
        out_npz = tmp_path / "fit_out.npz"

        # Complete with ADMM + L1 + NPZ output
        rc = cli_main(
            [
                "fit",
                str(npy_path),
                "--gamma",
                "0.4",
                "--solver",
                "admm",
                "--penalty",
                "l1",
                "--n-neighbors",
                "5",
                "--bandwidth",
                "1.5",
                "--output",
                str(out_npz),
                "--json",
            ]
        )
        assert rc == 0
        res_admm = json.loads(capsys.readouterr().out)
        assert res_admm["converged"] is True
        assert res_admm["solver"] == "admm"
        assert res_admm["penalty"] == "l1"
        with np.load(out_npz) as saved:
            assert saved["centers"].shape == X.shape
            assert saved["labels"].shape == (len(X),)

        # Missing CSV (with NaN and empty cell)
        miss_csv = tmp_path / "missing.csv"
        X_miss = X.copy()
        X_miss[0, 0] = np.nan
        rows = []
        for idx, row in enumerate(X_miss):
            cells = ["" if (idx == 1 and j == 1) else ("NaN" if np.isnan(v) else f"{v:.5f}") for j, v in enumerate(row)]
            rows.append(",".join(cells))
        miss_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

        rc = cli_main(
            [
                "fit",
                str(miss_csv),
                "--model",
                "missing",
                "--gamma",
                "0.2",
                "--tol",
                "1e-5",
                "--json",
            ]
        )
        assert rc == 0
        res_miss = json.loads(capsys.readouterr().out)
        assert res_miss["converged"] is True
        assert res_miss["model"] == "missing"
        assert res_miss["solver"] == "pdhg"

        # Generalized Poisson on NPZ
        counts = np.vstack([np.ones((4, 2)), 8.0 * np.ones((4, 2))])
        npz_path = tmp_path / "counts.npz"
        np.savez(npz_path, X=counts)
        rc = cli_main(
            [
                "fit",
                str(npz_path),
                "--loss",
                "poisson",
                "--gamma",
                "0.2",
                "--n-neighbors",
                "3",
                "--json",
            ]
        )
        assert rc == 0
        res_gen = json.loads(capsys.readouterr().out)
        assert res_gen["model"] == "generalized"
        assert res_gen["loss"] == "poisson"
        assert res_gen["solver"] == "ssnal"
        assert res_gen["converged"] is True

        # Sparse on JSON with screening
        json_path = tmp_path / "data.json"
        json_path.write_text(json.dumps({"X": X.tolist()}), encoding="utf-8")
        rc = cli_main(
            [
                "fit",
                str(json_path),
                "--model",
                "sparse",
                "--gamma",
                "0.2",
                "--alpha",
                "0.5",
                "--tol",
                "1e-5",
                "--screen",
                "--json",
            ]
        )
        assert rc == 0
        res_sp = json.loads(capsys.readouterr().out)
        assert res_sp["model"] == "sparse"
        assert res_sp["converged"] is True
        assert "screening" in res_sp

        # Biclustering
        rc = cli_main(
            [
                "fit",
                str(npy_path),
                "--model",
                "biclustering",
                "--gamma",
                "0.2",
                "--tol",
                "1e-5",
                "--json",
            ]
        )
        assert rc == 0
        res_bi = json.loads(capsys.readouterr().out)
        assert res_bi["model"] == "biclustering"
        assert res_bi["converged"] is True
        assert "n_column_clusters" in res_bi

    def test_path_command(self, tmp_path, capsys):
        rng = np.random.default_rng(11)
        X = np.vstack(
            [
                rng.normal(loc=0.0, scale=0.1, size=(6, 2)),
                rng.normal(loc=1.0, scale=0.1, size=(6, 2)),
            ]
        )
        npy_path = tmp_path / "path_blobs.npy"
        np.save(npy_path, X)

        rc = cli_main(
            [
                "path",
                str(npy_path),
                "--gammas",
                "0.0,0.3,5.0",
                "--n-neighbors",
                "7",
                "--bandwidth",
                "1.0",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        entries = payload["path"]
        assert len(entries) == 3
        assert [e["gamma"] for e in entries] == [0.0, 0.3, 5.0]
        assert all(e["converged"] for e in entries)
        assert entries[0]["n_clusters"] == len(X)
        assert entries[1]["n_clusters"] == 2
        assert entries[2]["n_clusters"] == 1
        for entry in entries:
            assert entry["relative_gap"] <= 1e-6
            assert entry["kkt_residual"] <= 1e-6
            assert np.isfinite(entry["center_error_bound"])

    def test_error_exit_code_and_console_script(self, tmp_path, capsys):
        rc = cli_main(["fit", str(tmp_path / "does_not_exist.csv"), "--gamma", "0.5", "--json"])
        assert rc == 2
        err = json.loads(capsys.readouterr().out)
        assert err["status_code"] == "failed"
        assert "error" in err

        # Verify installed console script and `python -m ssnalclust`
        script = Path(sys.executable).parent / "ssnalclust"
        assert script.exists(), f"Expected installed CLI script at {script}"
        proc = subprocess.run(
            [str(script), "doctor", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(proc.stdout)["package"] == "ssnalclust"

        mod_proc = subprocess.run(
            [sys.executable, "-m", "ssnalclust", "capabilities", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "complete" in json.loads(mod_proc.stdout)["models"]


def test_agent_entrypoints_and_doc_cleanliness():
    agents_md = ROOT / "AGENTS.md"
    llms_txt = ROOT / "llms.txt"
    assert agents_md.exists() and len(agents_md.read_text(encoding="utf-8")) > 500
    assert llms_txt.exists() and len(llms_txt.read_text(encoding="utf-8")) > 500
    newton_doc = (ROOT / "docs" / "newton_operator.md").read_text(encoding="utf-8")
    assert "Context7" not in newton_doc
    assert "NewtonOperator.lean" in newton_doc
