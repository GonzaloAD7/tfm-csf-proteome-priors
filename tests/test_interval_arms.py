"""Tests of the preselection and the comparators on the interval table.

Everything runs on synthetic cohorts with the synthetic log2 proteome of
``tests/test_coxnet.py`` (plate effects, a common axis, missing cells and six
proteins tied to the hazard), except the last test, which reads the written
fold tables and skips when they are absent. Assertion messages give counts
and aggregates, never RIDs.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from pandas.testing import assert_frame_equal
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sksurv.linear_model import CoxPHSurvivalAnalysis
from statsmodels.duration.hazard_regression import PHReg

from tests.test_coxnet import _data, _splits, _synthetic_project
from tests.test_nested_cv import _options, _scrambled, _store
from tfm.data.fold_pipeline import FoldSpec, fold_matrices
from tfm.evaluation.metrics import concordance, make_structured_target
from tfm.models.interval_arms import (
    ALL_PROTEINS,
    FEATURE_OPTIONS,
    HGB_L2_REGULARIZATION,
    HGB_LEARNING_RATE,
    HGB_MAX_LEAF_NODES,
    HGB_N_TRIALS,
    LOGIT_INVERSE_PENALTIES,
    LOGIT_TOL,
    HgbIntervalArm,
    HgbIntervalSettings,
    LogitIntervalArm,
    LogitIntervalSettings,
    fit_interval_logit_path,
    logit_probabilities_at,
    normalize_feature_options,
    prepare_interval_fold,
)
from tfm.models.tabpfn_survival import (
    PRESELECTION_COLUMNS,
    TIME_COLUMN,
    boundary_horizons,
    build_interval_table,
    interval_boundaries,
    interval_rows,
    preselect_univariate_cox,
    univariate_cox,
)
from tfm.training.nested_cv import (
    Arm,
    CohortData,
    FoldData,
    G0NotPassedError,
    PredictionStore,
    cw_from_fold_table,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
    surv_column,
)

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "07a_interval_comparators.py"
_CONFIG = _ROOT / "configs" / "interval_comparators.yaml"
_SURV_TIMES: tuple[float, ...] = (730.0, 1095.0)
#: Small grids keep the synthetic runs fast (150 proteins, ~100 train rows).
_OPTIONS: tuple[str, ...] = ("all", "10", "40")
_LOGIT = LogitIntervalSettings(
    feature_options=_OPTIONS, inverse_penalties=(1e-3, 1e-2, 1e-1, 1.0)
)
_HGB = HgbIntervalSettings(
    feature_options=_OPTIONS, n_trials=5, n_startup_trials=3, max_iter=20
)
_SIGNAL = {f"{1000 + k}-1" for k in range(6)}


def _interval_options() -> Any:
    return replace(
        _options(survival_times=_SURV_TIMES), survival_times_fn=boundary_horizons
    )


def _run(
    tmp: Path,
    arm: Any,
    data: CohortData,
    splits: dict[int, Any],
    reps: list[int],
    **kwargs: Any,
) -> PredictionStore:
    store = _store(tmp)
    run_nested_cv(
        arm, splits, reps, data=data, store=store, options=_interval_options(), **kwargs
    )
    return store


def _survival_table(
    n: int = 160, p: int = 25, seed: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Patients × proteins, day times (with ties), events and C_i."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    eta = 0.7 * x[:, 0] - 0.5 * x[:, 1] + 0.3 * x[:, 2]
    event_time = np.round(rng.exponential(900.0 * np.exp(-eta))) + 1.0
    censor = np.round(rng.uniform(600.0, 2500.0, n))
    event = event_time <= censor
    time = np.where(event, event_time, censor)
    censor_time = np.where(event, time + 800.0, time)
    return x, time, event, censor_time


# -----------------------------------------------------------------------------
# Preselection.
# -----------------------------------------------------------------------------


def test_univariate_cox_matches_statsmodels() -> None:
    """β, SE and Wald z of every column equal statsmodels' PHReg with Breslow
    ties (and β scikit-survival's unpenalized Cox); a constant column gets
    z = 0; ranking ties go to the earlier column."""
    x, time, event, _ = _survival_table()
    x[:, 7] = 0.0  # constant on the train fold
    x[:, 9] = x[:, 1]  # identical to column 1: same |z|, ranked after it
    fit = univariate_cox(x, time, event)
    assert fit.converged.all() and fit.n_iter.max() <= 10
    for j in (0, 1, 2, 3, 12, 24):
        reference = PHReg(
            time, x[:, [j]], status=event.astype(int), ties="breslow"
        ).fit()
        assert fit.beta[j] == pytest.approx(reference.params[0], abs=1e-10)
        assert fit.se[j] == pytest.approx(reference.bse[0], rel=1e-9)
        assert fit.z[j] == pytest.approx(
            reference.params[0] / reference.bse[0], abs=1e-8
        )
        y = make_structured_target(event, time)
        sksurv = CoxPHSurvivalAnalysis(alpha=0.0, ties="breslow").fit(x[:, [j]], y)
        assert fit.beta[j] == pytest.approx(float(sksurv.coef_[0]), abs=1e-6)
    assert fit.beta[7] == 0.0 and fit.z[7] == 0.0 and math.isinf(fit.se[7])
    ranking = fit.ranking().tolist()
    assert fit.z[9] == fit.z[1]
    assert ranking.index(1) + 1 == ranking.index(9)
    table = fit.table()
    assert tuple(table.columns) == PRESELECTION_COLUMNS
    assert sorted(table["rank"]) == list(range(1, 26))
    assert int(table.loc[table["rank"] == 1, "protein"].index[0]) == ranking[0]

    with pytest.raises(ValueError):
        univariate_cox(np.where(x > 2.5, np.nan, x), time, event)
    with pytest.raises(ValueError):
        univariate_cox(x, time, np.zeros_like(event))
    with pytest.raises(ValueError):
        univariate_cox(x[:-1], time, event)


def test_preselect_univariate_cox_top_k() -> None:
    """The top k by |z| (signal columns first), returned in the input order."""
    x, time, event, _ = _survival_table()
    frame = pd.DataFrame(x, columns=[f"P{j:02d}" for j in range(x.shape[1])])
    y = make_structured_target(event, time)
    fit = univariate_cox(frame, time, event)
    assert set(preselect_univariate_cox(frame, y, 2)) == {"P00", "P01"}
    top3 = preselect_univariate_cox(frame, y, 3)
    assert {"P00", "P01"} < set(top3)
    assert list(top3) == sorted(top3)
    top10 = preselect_univariate_cox(frame, y, 10)
    order = np.argsort(-np.abs(fit.z), kind="mergesort")[:10]
    assert set(top10) == {f"P{j:02d}" for j in order}
    assert preselect_univariate_cox(frame, y, 25) == tuple(frame.columns)
    for bad in (0, 26, 2.5):
        with pytest.raises(ValueError):
            preselect_univariate_cox(frame, y, bad)  # type: ignore[arg-type]


def test_preselection_uses_train_only(tmp_path: Path) -> None:
    """The stored preselection of an outer fold is the univariate Cox of that
    fold's train matrix and train outcomes only; scrambling the test fold's
    proteome or labels leaves it, the choice and the inner predictions
    unchanged."""
    data, cohort = _data()
    splits = _splits(cohort)
    stored: dict[str, pd.DataFrame] = {}
    params: dict[str, list[str]] = {}
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        store = _run(
            tmp_path / label,
            LogitIntervalArm(_LOGIT),
            variant,
            splits,
            [1],
            outer_folds=[0],
        )
        stored[label] = pd.read_parquet(
            store.artifact_path("logit_interval", "preselection")
        )
        params[label] = read_fold_table(store, "logit_interval")["params"].tolist()
        stored[label + "_inner"] = read_inner_predictions(store, "logit_interval")
    for label in ("proteome", "labels"):
        assert_frame_equal(stored[label], stored["base"])
        assert_frame_equal(stored[label + "_inner"], stored["base_inner"])
        assert params[label] == params["base"]

    assert data.proteome is not None
    fold = splits[1][0]
    train = tuple(int(r) for r in fold["train_rids"])
    m = fold_matrices(data.proteome, FoldSpec(1, 0, None, train, tuple(test_rids)))
    labels = data.labels.loc[list(train)]
    expected = univariate_cox(
        m.X_train, labels["time"].to_numpy(), labels["event"].to_numpy()
    ).table()
    got = stored["base"].drop(columns=["rep", "outer_fold", "mask_id", "seed"])
    assert_frame_equal(got.reset_index(drop=True), expected)
    # The signal proteins lead the ranking.
    top = set(got.sort_values("rank")["protein"].head(4))
    assert len(top & _SIGNAL) >= 3


# -----------------------------------------------------------------------------
# The logistic regression on the interval table.
# -----------------------------------------------------------------------------


def _rows(
    x: np.ndarray, time: np.ndarray, event: np.ndarray, censor: np.ndarray, K: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bounds = interval_boundaries(time[event], K)
    index, y = interval_rows(time, event, censor, bounds)
    return (
        bounds,
        index["patient"].to_numpy(),
        index["boundary"].to_numpy() - 1,
        np.asarray(y),
    )


def _newton_reference(
    x: np.ndarray, patient: np.ndarray, boundary: np.ndarray, y: np.ndarray, C: float
) -> tuple[np.ndarray, np.ndarray]:
    """Independent fit: Newton's method on C Σ ℓ + ½‖β‖² over the expanded
    rows, with the intercepts as one-hot columns left out of the penalty."""
    n_b = int(boundary.max()) + 1
    design = np.hstack([np.eye(n_b)[boundary], x[patient]])
    penalty = np.r_[np.zeros(n_b), np.ones(x.shape[1])]
    theta = np.zeros(design.shape[1])
    for _ in range(100):
        p = expit(design @ theta)
        grad = C * design.T @ (p - y) + penalty * theta
        hess = C * (design * (p * (1 - p))[:, None]).T @ design + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.abs(step).max() < 1e-13:
            break
    return theta[:n_b], theta[n_b:]


def test_logistic_interval_known_case() -> None:
    """(1) With one boundary the fit is scikit-learn's L2 logistic regression
    with its unpenalized intercept (same C convention); (2) as C → 0, β → 0
    and α_k → the logit of the share of positives at t_k; (3) with four
    boundaries it equals an independent Newton fit of the same objective."""
    x, time, event, censor = _survival_table(n=140, p=6)
    bounds, patient, boundary, y = _rows(x, time, event, censor)

    one = boundary == 1
    for C in (0.01, 1.0, 10.0):
        (solution,) = fit_interval_logit_path(
            x, patient[one], np.zeros(int(one.sum()), dtype=int), y[one], [C], tol=1e-10
        )
        reference = LogisticRegression(C=C, tol=1e-10, max_iter=100_000).fit(
            x[patient[one]], y[one]
        )
        np.testing.assert_allclose(solution.coef, reference.coef_[0], atol=1e-6)
        assert solution.intercepts[0] == pytest.approx(
            reference.intercept_[0], abs=1e-6
        )
        assert solution.converged

    (tiny,) = fit_interval_logit_path(x, patient, boundary, y, [1e-10], tol=1e-12)
    shares = np.array([y[boundary == k].mean() for k in range(4)])
    np.testing.assert_allclose(tiny.intercepts, logit(shares), atol=1e-8)
    assert np.abs(tiny.coef).max() < 1e-7

    for C in (0.01, 1.0):
        (solution,) = fit_interval_logit_path(x, patient, boundary, y, [C], tol=1e-10)
        alpha, beta = _newton_reference(x, patient, boundary, y.astype(float), C)
        np.testing.assert_allclose(solution.intercepts, alpha, atol=1e-6)
        np.testing.assert_allclose(solution.coef, beta, atol=1e-6)
        p = solution.boundary_probs(x)
        np.testing.assert_allclose(
            p, expit(alpha[None, :] + (x @ beta)[:, None]), atol=1e-6
        )
    assert bounds.size == 4


def test_boundary_intercepts_unpenalized() -> None:
    """The intercepts are free parameters: at every C of the grid the score
    equations Σ_{rows at t_k} (p̂ − y) = 0 hold, and shifting every feature
    by a constant moves only the intercepts. One-hot boundary columns left in
    scikit-learn's penalty (no rescaling) break both."""
    x, time, event, censor = _survival_table(n=150, p=40)
    _, patient, boundary, y = _rows(x, time, event, censor)
    # The arm's own settings: the intercept components of the gradient of the
    # objective / rows are the residuals / rows, so they fall below its tol.
    path = fit_interval_logit_path(x, patient, boundary, y, LOGIT_INVERSE_PENALTIES)
    for solution in path:
        z = solution.intercepts[boundary] + (x @ solution.coef)[patient]
        residual = np.bincount(boundary, weights=expit(z) - y, minlength=4)
        assert np.abs(residual).max() / y.size < LOGIT_TOL, solution.C
    assert all(s.converged for s in path)
    # Intercepts ordered like the cumulative labels (more positives later).
    assert all(np.all(np.diff(s.intercepts) > 0) for s in path[:6])

    shift = np.linspace(-2.0, 3.0, x.shape[1])
    for C in (1e-3, 0.1):
        (base,) = fit_interval_logit_path(x, patient, boundary, y, [C], tol=1e-10)
        (moved,) = fit_interval_logit_path(
            x + shift, patient, boundary, y, [C], tol=1e-10
        )
        np.testing.assert_allclose(moved.coef, base.coef, atol=1e-6)
        np.testing.assert_allclose(
            moved.intercepts, base.intercepts - shift @ base.coef, atol=1e-6
        )

    one_hot = np.eye(4)[boundary]
    penalized = LogisticRegression(C=1e-3, fit_intercept=False, max_iter=10_000).fit(
        np.hstack([one_hot, x[patient]]), y
    )
    z = np.hstack([one_hot, x[patient]]) @ penalized.coef_[0]
    residual = np.bincount(boundary, weights=expit(z) - y, minlength=4)
    assert np.abs(residual).max() / y.size > 1e-2

    with pytest.raises(ValueError, match="single class"):
        fit_interval_logit_path(x, patient, boundary, np.zeros_like(y), [1.0])


def test_logit_probabilities_at() -> None:
    """At the boundaries: the clipped probabilities; between them: monotone in
    t; outside: constant; non-increasing intercepts use their running max."""
    bounds = np.array([300.0, 600.0, 900.0, 1500.0])
    intercepts = np.array([-2.0, -1.0, -1.2, 0.5])
    eta = np.array([-1.0, 0.0, 2.0])
    at_bounds = logit_probabilities_at(bounds, intercepts, eta, bounds)
    clipped = np.maximum.accumulate(expit(intercepts[None, :] + eta[:, None]), axis=1)
    np.testing.assert_allclose(at_bounds, clipped, atol=1e-15)
    grid = np.linspace(0.0, 2500.0, 101)
    curve = logit_probabilities_at(bounds, intercepts, eta, grid)
    assert np.all(np.diff(curve, axis=1) >= 0)
    np.testing.assert_allclose(
        curve[:, grid <= 300.0], clipped[:, [0]] * np.ones((1, 13))
    )
    np.testing.assert_allclose(curve[:, -1], clipped[:, -1])
    mid = logit_probabilities_at(bounds, intercepts, eta, [450.0])[:, 0]
    np.testing.assert_allclose(mid, expit(-1.5 + eta))
    with pytest.raises(ValueError):
        logit_probabilities_at(bounds, intercepts[:3], eta, [450.0])


def _fold_surv(predictions: pd.DataFrame) -> list[np.ndarray]:
    """Per test fold, the stored survival columns of that fold, by time."""
    columns = [c for c in predictions.columns if c.startswith("surv_")]
    curves = []
    for _, group in predictions.groupby(["rep", "outer_fold"]):
        present = [c for c in columns if group[c].notna().all()]
        present.sort(key=lambda c: float(c[len("surv_") :]))
        assert len(present) == 6  # four boundaries + 730 + 1,095 days
        curves.append(group[present].to_numpy())
    return curves


def test_logit_interval_arm_runs(tmp_path: Path) -> None:
    """Predictions, survival at the boundaries and at 730 and 1,095 days
    (in [0, 1], non-increasing in t), inner predictions, artifacts and the
    choice = the best mean inner C."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, LogitIntervalArm(_LOGIT), data, splits, [1, 2])
    name = "logit_interval"
    predictions = read_predictions(store, name)
    assert len(predictions) == 2 * data.n
    for curve in _fold_surv(predictions):
        assert np.all((curve >= 0) & (curve <= 1))
        assert np.all(np.diff(curve, axis=1) <= 1e-12)
    inner = read_inner_predictions(store, name)
    assert len(inner) == sum(len(f["train_rids"]) for r in splits for f in splits[r])

    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    coef = pd.read_parquet(store.artifact_path(name, "coef"))
    preselection = pd.read_parquet(store.artifact_path(name, "preselection"))
    assert len(table) == len(fits) == 6
    assert len(preselection) == 6 * 150
    for row, (_, fit) in zip(table.itertuples(), fits.iterrows(), strict=True):
        params = json.loads(row.params)
        assert params["features"] in _OPTIONS
        assert set(params["inner_c"]) == set(_OPTIONS)
        chosen = params["inner_c"][params["features"]][params["c_index"]]
        finite = [
            c for grid in params["inner_c"].values() for c in grid if c is not None
        ]
        assert chosen == max(finite)
        assert fit["C"] == params["C"] == _LOGIT.inverse_penalties[params["c_index"]]
        assert fit["features"] == params["features"]
        n_coef = len(
            coef[(coef["rep"] == row.rep) & (coef["outer_fold"] == row.outer_fold)]
        )
        assert n_coef == (
            150 if params["features"] == ALL_PROTEINS else int(params["features"])
        )
        assert fit["n_rows"] > fit["n_positive"] > 0
        assert params["not_converged"] == 0 and fit["path_not_converged"] == 0
        assert fit["t1_days"] < fit["t2_days"] < fit["t3_days"] < fit["t4_days"]
    assert cw_from_fold_table(table) > 0.65


def test_logit_interval_uses_fold_pipeline(tmp_path: Path) -> None:
    """The arm's grid, choice and predictions are those computed by hand on
    the fold pipeline's matrices: boundaries, preselection and rows from each
    inner train fold, the path scored on its validation fold by r̂, the refit
    on the outer train fold; survival at the boundaries and at 730 and 1,095
    days by the rules of the module."""
    data, cohort = _data()
    splits = _splits(cohort)
    store = _run(tmp_path, LogitIntervalArm(_LOGIT), data, splits, [1], outer_folds=[0])
    params = json.loads(read_fold_table(store, "logit_interval")["params"].iloc[0])
    stored = read_predictions(store, "logit_interval").set_index("RID")
    assert data.proteome is not None
    labels = data.labels
    penalties = _LOGIT.inverse_penalties

    def outcomes(rids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frame = labels.loc[list(rids)]
        return (
            frame["time"].to_numpy(float),
            frame["event"].to_numpy(bool),
            frame["censor_time"].to_numpy(float),
        )

    def fit_path(X: pd.DataFrame, rids: tuple[int, ...], option: str, n: int) -> Any:
        time, event, censor = outcomes(rids)
        bounds = interval_boundaries(time[event])
        uc = univariate_cox(X, time, event)
        cols = (
            np.arange(X.shape[1])
            if option == ALL_PROTEINS
            else uc.top_positions(int(option))
        )
        index, y = interval_rows(time, event, censor, bounds)
        path = fit_interval_logit_path(
            X.to_numpy(np.float64)[:, cols],
            index["patient"].to_numpy(),
            index["boundary"].to_numpy() - 1,
            y,
            penalties[:n],
        )
        return bounds, cols, path

    def risk(solution: Any, x: np.ndarray) -> np.ndarray:
        # r^ = mean_k (1 - S(t_k)), S(t_k) = 1 - max_{l <= k} p(t_l).
        p = expit(solution.intercepts[None, :] + (x @ solution.coef)[:, None])
        surv = 1.0 - np.maximum.accumulate(p, axis=1)
        return np.mean(1.0 - surv, axis=1)

    fold = splits[1][0]
    grid = np.full((len(_OPTIONS), 2, len(penalties)), np.nan)
    for j, inner in enumerate(fold["inner_folds"]):
        itrain = tuple(int(r) for r in inner["train_rids"])
        ival = tuple(int(r) for r in inner["val_rids"])
        m = fold_matrices(data.proteome, FoldSpec(1, 0, j, itrain, ival))
        val_time, val_event, _ = outcomes(ival)
        target = make_structured_target(val_event, val_time)
        for o, option in enumerate(_OPTIONS):
            _, cols, path = fit_path(m.X_train, itrain, option, len(penalties))
            x_val = m.X_test.to_numpy(np.float64)[:, cols]
            for c, solution in enumerate(path):
                grid[o, j, c] = concordance(target, risk(solution, x_val))
    mean_c = np.nanmean(grid, axis=1)
    for o, option in enumerate(_OPTIONS):
        np.testing.assert_allclose(params["inner_c"][option], mean_c[o], atol=1e-12)
    flat = int(np.argmax(mean_c.ravel()))
    assert (params["features"], params["c_index"]) == (
        _OPTIONS[flat // len(penalties)],
        flat % len(penalties),
    )

    train = tuple(int(r) for r in fold["train_rids"])
    test = tuple(int(r) for r in fold["test_rids"])
    outer = fold_matrices(data.proteome, FoldSpec(1, 0, None, train, test))
    bounds, cols, path = fit_path(
        outer.X_train, train, params["features"], params["c_index"] + 1
    )
    x_test = outer.X_test.to_numpy(np.float64)[:, cols]
    expected = risk(path[-1], x_test)
    np.testing.assert_allclose(stored.loc[list(test), "risk"], expected, atol=1e-12)
    p = expit(path[-1].intercepts[None, :] + (x_test @ path[-1].coef)[:, None])
    surv = 1.0 - np.maximum.accumulate(p, axis=1)
    for k, t in enumerate(bounds):
        column = surv_column(float(t))
        np.testing.assert_allclose(
            stored.loc[list(test), column], surv[:, k], atol=1e-12
        )
    eta = x_test @ path[-1].coef
    for t in _SURV_TIMES:
        expected_t = 1.0 - logit_probabilities_at(bounds, path[-1].intercepts, eta, [t])
        np.testing.assert_allclose(
            stored.loc[list(test), f"surv_{int(t)}"], expected_t[:, 0], atol=1e-12
        )


@pytest.mark.parametrize("arm_name", ["logit_interval", "hgb_interval"])
def test_interval_arms_no_leakage(tmp_path: Path, arm_name: str) -> None:
    """The test fold reaches nothing fitted: changing its proteome or labels
    leaves the params, the inner predictions and every artifact unchanged;
    only a changed proteome moves the test predictions."""
    data, cohort = _data()
    splits = _splits(cohort)
    test_rids = [int(r) for r in splits[1][0]["test_rids"]]
    runs: dict[str, dict[str, pd.DataFrame]] = {}
    for label in ("base", "proteome", "labels"):
        variant = data if label == "base" else _scrambled(data, test_rids, label)
        arm = (
            LogitIntervalArm(_LOGIT)
            if arm_name == "logit_interval"
            else HgbIntervalArm(_HGB)
        )
        store = _run(tmp_path / label, arm, variant, splits, [1], outer_folds=[0])
        runs[label] = {
            "pred": read_predictions(store, arm_name),
            "inner": read_inner_predictions(store, arm_name),
            "table": read_fold_table(store, arm_name),
            "fit": pd.read_parquet(store.artifact_path(arm_name, "fit")),
            "preselection": pd.read_parquet(
                store.artifact_path(arm_name, "preselection")
            ),
        }
    base = runs["base"]
    for label in ("proteome", "labels"):
        changed = runs[label]
        assert changed["table"]["params"].tolist() == base["table"]["params"].tolist()
        for key in ("inner", "fit", "preselection"):
            assert_frame_equal(changed[key], base[key])
    assert_frame_equal(runs["labels"]["pred"], base["pred"])
    assert not np.allclose(runs["proteome"]["pred"]["risk"], base["pred"]["risk"])


# -----------------------------------------------------------------------------
# Gradient boosting.
# -----------------------------------------------------------------------------


def test_hgb_interval_arm_runs(tmp_path: Path) -> None:
    """Optuna runs the trials of the settings, the best trial (first maximum)
    is refitted, two runs are identical, and the model is monotone in t."""
    data, cohort = _data()
    splits = _splits(cohort, seeds=(0,))
    stores = [
        _run(tmp_path / str(k), HgbIntervalArm(_HGB), data, splits, [1]) for k in (0, 1)
    ]
    name = "hgb_interval"
    table = read_fold_table(stores[0], name)
    assert table.equals(read_fold_table(stores[1], name))
    assert_frame_equal(
        read_predictions(stores[0], name), read_predictions(stores[1], name)
    )
    fits = pd.read_parquet(stores[0].artifact_path(name, "fit"))
    for row, (_, fit) in zip(table.itertuples(), fits.iterrows(), strict=True):
        params = json.loads(row.params)
        trials = params["trials"]
        assert len(trials) == _HGB.n_trials and params["n_trials_failed"] == 0
        values = [t["mean_c"] for t in trials]
        assert params["best_trial"] == values.index(max(values))
        assert params["inner_c"] == max(values)
        best = trials[params["best_trial"]]
        for key in ("features", "learning_rate", "max_leaf_nodes", "l2_regularization"):
            assert params[key] == best[key]
        assert HGB_LEARNING_RATE[0] <= params["learning_rate"] <= HGB_LEARNING_RATE[1]
        assert fit["features"] == params["features"]
        assert int(fit["n_trees"]) == _HGB.max_iter
        assert fit["train_clip_fraction"] == 0.0 and params["max_clip_fraction"] == 0.0
    for curve in _fold_surv(read_predictions(stores[0], name)):
        assert np.all(np.diff(curve, axis=1) <= 1e-12)

    # The fitted model itself is non-decreasing in t for any patient.
    fold = splits[1][0]
    train_rids = tuple(int(r) for r in fold["train_rids"])
    assert data.proteome is not None
    m = fold_matrices(
        data.proteome,
        FoldSpec(1, 0, None, train_rids, tuple(int(r) for r in fold["test_rids"])),
    )
    labels = data.labels.loc[list(train_rids)]
    train = FoldData(
        1,
        0,
        None,
        "train",
        train_rids,
        data.clinical.loc[list(train_rids)],
        m.X_train,
        labels["time"].to_numpy(float),
        labels["event"].to_numpy(bool),
        labels["censor_time"].to_numpy(float),
    )
    params = json.loads(table["params"].iloc[0])
    model = HgbIntervalArm(_HGB).fit(train, params, -1)
    probs = model.probs_at(m.X_test, list(np.linspace(0.0, 3000.0, 61)))
    assert np.all(np.diff(probs, axis=1) >= 0)
    assert model.model.n_features_in_ == len(model.features) + 1
    assert model.model.feature_names_in_[0] == TIME_COLUMN


# -----------------------------------------------------------------------------
# Settings, configuration and bad inputs.
# -----------------------------------------------------------------------------


def test_interval_settings_and_config() -> None:
    """The design's grids by default, equal to the versioned config; the arms
    follow the runner's protocol; bad settings raise."""
    assert FEATURE_OPTIONS == ("all", "250", "500", "1000", "2000")
    np.testing.assert_allclose(LOGIT_INVERSE_PENALTIES, np.logspace(-4, 2, 12))
    assert (HGB_LEARNING_RATE, HGB_MAX_LEAF_NODES, HGB_L2_REGULARIZATION) == (
        (0.01, 0.3),
        (7, 15, 31),
        (1e-3, 10.0),
    )
    assert HGB_N_TRIALS == 20
    block = OmegaConf.load(_CONFIG).interval
    options = list(block.feature_options)
    assert normalize_feature_options(options) == FEATURE_OPTIONS
    assert (
        LogitIntervalSettings.from_config(block.logit, options)
        == LogitIntervalSettings()
    )
    assert (
        HgbIntervalSettings.from_config(block.hgb, options, 42) == HgbIntervalSettings()
    )
    # The fixed settings of every boosting fit: no internal split of the rows
    # (early stopping would separate one patient's rows), t_k monotone.
    params = HgbIntervalSettings().estimator(0.1, 15, 1.0).get_params()
    assert params["early_stopping"] is False
    assert params["monotonic_cst"] == {TIME_COLUMN: 1}
    assert (params["max_iter"], params["max_bins"], params["min_samples_leaf"]) == (
        100,
        255,
        20,
    )
    assert (params["max_features"], params["random_state"]) == (1.0, 42)
    for arm in (LogitIntervalArm(), HgbIntervalArm()):
        assert isinstance(arm, Arm) and arm.uses_proteomics
        json.dumps(arm.config)
    assert LogitIntervalArm().name == "logit_interval"
    assert HgbIntervalArm().name == "hgb_interval"
    for bad_options in ([], ["all", "all"], ["some"], [0]):
        with pytest.raises(ValueError):
            normalize_feature_options(bad_options)
    for bad in (
        {"inverse_penalties": ()},
        {"inverse_penalties": (1.0, 0.1)},
        {"inverse_penalties": (0.0, 1.0)},
        {"max_iter": 0},
        {"tol": 0.0},
    ):
        with pytest.raises(ValueError):
            LogitIntervalSettings(**bad)
    for bad in (
        {"learning_rate": (0.3, 0.01)},
        {"l2_regularization": (0.0, 1.0)},
        {"max_leaf_nodes": (7, 7)},
        {"n_trials": 0},
    ):
        with pytest.raises(ValueError):
            HgbIntervalSettings(**bad)


def test_interval_arms_reject_bad_inputs() -> None:
    """No proteome, a chosen C off its grid, or other test columns."""
    data, cohort = _data(n=90)
    splits = _splits(cohort, seeds=(0,))
    fold = splits[1][0]
    rids = tuple(int(r) for r in fold["train_rids"])
    assert data.proteome is not None
    m = fold_matrices(
        data.proteome,
        FoldSpec(1, 0, None, rids, tuple(int(r) for r in fold["test_rids"])),
    )
    labels = data.labels.loc[list(rids)]
    train = FoldData(
        1,
        0,
        None,
        "train",
        rids,
        data.clinical.loc[list(rids)],
        m.X_train,
        labels["time"].to_numpy(float),
        labels["event"].to_numpy(bool),
        labels["censor_time"].to_numpy(float),
    )
    arm = LogitIntervalArm(_LOGIT)
    no_proteome = replace(train, X=None)
    with pytest.raises(ValueError, match="no proteome"):
        prepare_interval_fold(no_proteome)
    with pytest.raises(ValueError, match="outcomes"):
        prepare_interval_fold(train.without_outcomes())
    params = {"features": "10", "C": 0.01, "c_index": 1}
    model = arm.fit(train, params, -1)
    assert model.solution.C == 0.01 and len(model.features) == 10
    with pytest.raises(ValueError, match="c_index"):
        arm.fit(train, {**params, "C": 0.1}, -1)
    reordered = replace(train.without_outcomes(), X=m.X_train.iloc[:, ::-1])
    with pytest.raises(ValueError, match="columns differ"):
        arm.predict_risk(model, reordered)
    # The pooled table of the boosting arm has t_k first and the options' columns.
    fitted = prepare_interval_fold(train)
    table = build_interval_table(
        m.X_train.iloc[:, fitted.positions("10")],
        train.time,
        train.event,
        train.censor_time,
        fitted.boundaries,
    )
    assert table.X.columns[0] == TIME_COLUMN and table.X.shape[1] == 11
    np.testing.assert_array_equal(table.y, fitted.y)


# -----------------------------------------------------------------------------
# The script on a synthetic project.
# -----------------------------------------------------------------------------


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("interval_comparators", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _interval_cfg(cfg: DictConfig, model: str, root: Path) -> DictConfig:
    block = {
        "interval": {
            "model": model,
            "reps": [1],
            "outer_folds": None if model == "logit_interval" else [0],
            "store_mode": "merge",
            "survival_times_days": [730, 1095],
            "feature_options": ["all", 10, 40],
            "logit": {
                "log10_c_min": -3,
                "log10_c_max": 0,
                "n_c": 4,
                "max_iter": 10000,
                "tol": 1e-6,
            },
            "hgb": {
                "n_trials": 4,
                "n_startup_trials": 2,
                "learning_rate": [0.01, 0.3],
                "max_leaf_nodes": [7, 15, 31],
                "l2_regularization": [1e-3, 10.0],
                "max_iter": 15,
                "max_bins": 255,
                "min_samples_leaf": 20,
            },
            "outputs": {
                "arm_log": str(root / "reports" / "logs" / "interval_{arm}.txt")
            },
        }
    }
    merged = OmegaConf.merge(cfg, block)
    assert isinstance(merged, DictConfig)
    return merged


def test_interval_comparators_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script refuses to run before G0 (writing nothing), then runs both
    arms and logs their choices, boundaries and preselection with aggregates
    only."""
    script = _load_script(monkeypatch)
    closed_cfg, closed_base, _ = _synthetic_project(tmp_path / "closed", False)
    with pytest.raises(G0NotPassedError):
        script.run_interval_arm(
            _interval_cfg(closed_cfg, "logit_interval", tmp_path / "closed"),
            base_yaml=closed_base,
        )
    assert not (tmp_path / "closed" / "data" / "processed" / "predictions").exists()
    assert not (tmp_path / "closed" / "reports").exists()

    root = tmp_path / "open"
    cfg, base_yaml, rids = _synthetic_project(root, True)
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    tokens_rids = {str(int(r)) for r in rids}
    for model, n_units in (("logit_interval", 5), ("hgb_interval", 1)):
        summary = script.run_interval_arm(
            _interval_cfg(cfg, model, root), base_yaml=base_yaml
        )
        assert summary.n_units == n_units
        table = read_fold_table(store, model)
        assert len(table) == n_units and table["c_harrell"].notna().all()
        predictions = read_predictions(store, model)
        assert {"surv_730", "surv_1095"} <= set(predictions.columns)
        log_path = root / "reports" / "logs" / f"interval_{model}.txt"
        log = log_path.read_text(encoding="utf-8")
        for needle in (
            "G0 passed",
            "Boundaries t_k of the outer train folds",
            "Univariate Cox preselection",
            "GENE",
            "Monotone clip",
            "C_w",
        ):
            assert needle in log, (model, needle)
        for path in (log_path, store.fold_table_path(model)):
            text = path.read_text(encoding="utf-8")
            assert not text.count("\r"), path.name
            words = text.replace(",", " ").replace("[", " ").replace("]", " ").split()
            assert not tokens_rids & set(
                words
            ), f"{path.name} contains patient identifiers"
    with pytest.raises(ValueError, match="interval.model"):
        script.make_interval_arm(_interval_cfg(cfg, "coxnet", root))


# -----------------------------------------------------------------------------
# Real runs (skipped without the written outputs; aggregates only).
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("arm_name", ["logit_interval", "hgb_interval"])
def test_real_interval_arms_outputs(arm_name: str) -> None:
    """A written fold table: the 25 folds, every metric
    estimable, a valid choice per fold; with the artifacts, the preselection
    of every protein in every fold."""
    table_path = _ROOT / "reports" / "tables" / "folds" / f"{arm_name}.csv"
    if not table_path.exists():
        pytest.skip(f"{arm_name} fold table not present.")
    store = PredictionStore(
        _ROOT / "data" / "processed" / "predictions", table_path.parent
    )
    table = read_fold_table(store, arm_name)
    assert len(table) == 25
    assert sorted(table["rep"].unique()) == [1, 2, 3, 4, 5]
    assert set(table["n_test"]) == {67, 68}
    assert (table.groupby("rep")["n_test"].sum() == 339).all()
    assert (table.groupby("rep")["n_events"].sum() == 170).all()
    assert table[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
    for raw in table["params"]:
        params = json.loads(raw)
        assert params["features"] in FEATURE_OPTIONS
    path = store.artifact_path(arm_name, "preselection")
    if path.exists():
        preselection = pd.read_parquet(path)
        assert (preselection.groupby(["rep", "outer_fold"]).size() == 7005).all()
