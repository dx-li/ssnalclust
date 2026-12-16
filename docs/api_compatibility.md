# Estimator compatibility and transductive boundaries

`ssnalclust` implements scikit-learn's estimator protocol for parameter
inspection, cloning, input validation, learned attributes, and pipeline
integration across all five estimator classes. Because convex clustering
estimates all observation centroids jointly on a graph, every estimator is
transductive and does not define out-of-sample `predict`.

Conformance tests live in
[`test_estimator.py`](../tests/test_estimator.py),
[`test_model_estimators.py`](../tests/test_model_estimators.py), and
[`test_all_estimator_checks.py`](../tests/test_all_estimator_checks.py).

## scikit-learn estimator checks

| Estimator / configuration | Check coverage | Notes |
| --- | --- | --- |
| `ConvexClustering()` | Full `check_estimator` suite (except sample-weight duplication equivalence) | Positive `sample_weight` scales fidelity mass on a fixed graph; duplicating samples alters the graph topology, and zero masses are unsupported. |
| `GeneralizedConvexClustering()` (default Huber loss, `gamma=1.0`) | All protocol checks (documented `check_clustering` ARI exception at `gamma=1.0`) | Complete-graph `gamma=1.0` fuses the standardized check blobs into a single cluster. |
| `GeneralizedConvexClustering(gamma=0.04)` | Full `check_estimator` suite, zero exclusions | Exercises the complete clustering check collection including partition recovery. |
| `SparseConvexClustering()` (`gamma=1.0`) | All protocol checks (documented `check_clustering` ARI exception at `gamma=1.0`) | Complete-graph `gamma=1.0` fuses the standardized check blobs into a single cluster. |
| `SparseConvexClustering(gamma=0.04)` | Full `check_estimator` suite, zero exclusions | Exercises the complete clustering check collection including partition recovery. |
| `MissingConvexClustering` (exogenous complete-graph fixture, `gamma=0.04`) | Full `check_estimator` suite, zero exclusions | Fixture supplies an exogenous sample-count-only complete graph matching each check dataset's size. |
| `ConvexBiclustering()` | Full `BaseEstimator` check suite, zero exclusions | Produces joint row and column partitions (`row_labels_`, `column_labels_`) rather than a single `ClusterMixin` target. |

Pandas DataFrames are supported seamlessly when pandas is installed; pandas
remains an optional dependency at runtime.

### Default `gamma=1.0` and `check_clustering`

scikit-learn's `check_clustering` generates 50 standardized points in three
clusters and asserts an adjusted Rand index above 0.4. For `GeneralizedConvexClustering`
and `SparseConvexClustering`, the default complete graph with `gamma=1.0`
strongly regularizes those observations into one group. Both estimators are
therefore checked both at their defaults (with only `check_clustering` marked
as an expected failure) and at `gamma=0.04` with zero exclusions.

### Explicit graphs for `MissingConvexClustering`

`MissingConvexClustering` requires an explicit `weights` adjacency because
building a similarity graph from partially observed data is a modeling choice.
In `test_all_estimator_checks.py`, a test-only `MissingCompleteGraphFixture`
supplies an exogenous complete adjacency sized to each generated check dataset,
while separate direct tests verify `MissingConvexClustering(weights=W)` with
explicit masks, cloning, singleton identifiability, read-only arrays, and
nonconvergence handling.

## Supported protocol guarantees

- **Parameters and cloning**: `get_params`, `set_params`, and `sklearn.base.clone`
  operate strictly on constructor parameters. Cloning drops fitted state and
  copies array-valued graph parameters. Use low-level solver warm-start
  arguments (`x0`, `dual0`) or path APIs for warm starts.
- **Parameter validation before mutation**: All estimator hyperparameters
  (including `cluster_tol`) are validated before invoking the optimizer so a
  failed refit never leaves partially mutated learned attributes.
- **DataFrames and metadata**: DataFrames with string column names populate
  `feature_names_in_` and `n_features_in_`. Refitting on a NumPy array clears
  stale feature names. Returned `centers_` and `labels_` follow input row order.
- **Immutability and edge cases**: Read-only observation and adjacency arrays
  are never mutated. Single-sample complete inputs are supported across all
  models; a singleton with a missing entry raises `ValueError` as unidentifiable.
- **Nonconvergence reporting**: Nonconverged fits emit `ConvergenceWarning`
  while preserving full diagnostics (`result_`, `converged_`, `n_iter_`,
  `objective_`, `centers_`). Low-level `solve*` functions return the result
  directly without issuing warnings.

## Transductive modeling boundaries

- **No out-of-sample `predict`**: `fit_predict` partitions the supplied
  observations jointly; assigning new points requires refitting or an explicit
  downstream rule.
- **Graph alignment**: A fixed adjacency is indexed by row order. Permuting or
  subsetting samples requires applying the matching permutation or subgraph to
  `weights` (and matching column weights for biclustering).
- **Pipelines and likelihood domains**: Pipelines compose cleanly with
  `ConvexClustering`, though scaling changes graph distances and fidelity units.
  Logistic and Poisson losses require observations in `[0, 1]` and `[0, inf)`
  respectively; standardizing inputs changes the likelihood domain.
- **Model selection**: Generic `GridSearchCV` does not automatically update
  fixed graphs per split. For missing-entry reconstruction tuning on a fixed
  exogenous graph, use `select_gamma`.
