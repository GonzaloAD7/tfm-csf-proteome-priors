"""Tests of the clinical arms through the shared runner.

Everything runs on synthetic cohorts (the clinical covariates of
``tests/test_baselines.py`` plus synthetic CSF biomarkers), except the last two
tests, which read the real cohort or the written tables and skip when they are
absent. Assertion messages give counts and aggregates, never RIDs.
"""

from __future__ import annotations

import importlib.util
import json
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

from tests.test_baselines import _make_cohort, _make_splits
from tests.test_nested_cv import _BASELINE_ALPHAS, _options, _real_cfg, _store
from tfm.data.repeated_splits import (
    load_repeated_splits,
    make_repeated_splits,
    serialize_splits,
)
from tfm.data.splits import EXPECTED_COHORT_N
from tfm.evaluation.fold_summary import (
    ALL_REPS,
    FOLD_SUMMARY_COLUMNS,
    POOLED_COLUMNS,
    pooled_vs_within,
    summarize_fold_table,
)
from tfm.evaluation.metrics import (
    concordance,
    make_structured_target,
    within_fold_concordance,
)
from tfm.models.baselines import (
    CLINICAL_ARMS,
    CLINICAL_CATEGORICAL,
    CLINICAL_CONTINUOUS,
    CSF_BIOMARKERS,
    AlphaScore,
    ClinicalCoxArm,
    ClinicalCoxBaseline,
    best_alpha,
    breslow_survival,
    make_clinical_arm,
    run_clinical_baseline_cv,
    score_alpha,
    select_ridge_alpha,
)
from tfm.training.nested_cv import (
    NO_MASK,
    SEED_AVERAGE,
    Arm,
    CohortData,
    EvalSettings,
    PredictionStore,
    cw_from_fold_table,
    load_cohort_data,
    make_cohort_data,
    read_fold_table,
    read_inner_predictions,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
)

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "04_train_baselines.py"
_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
_ARM_NAMES: tuple[str, ...] = tuple(CLINICAL_ARMS)
_MONTH_DAYS = 30.4375
_SURV_TIMES: tuple[float, ...] = (365.0, 730.0, 1095.0)
_SATURATION_FLAG = "abeta42_saturated_high"
_SPLIT_SEEDS = (42, 43, 44, 45, 46)

_FOLD_TABLES = {
    name: _ROOT / "reports" / "tables" / "folds" / f"{name}.csv" for name in _ARM_NAMES
}
_CW_TABLE = _ROOT / "reports" / "tables" / "baseline_clinical_cw.csv"
_BASELINE_TABLE = _ROOT / "reports" / "tables" / "baseline_clinical.csv"


# -----------------------------------------------------------------------------
# Synthetic cohort with CSF biomarkers.
# -----------------------------------------------------------------------------


def _clinical_cohort(n: int = 150, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Covariates (with CSF biomarkers and a few NaN) and cohort."""
    covariates, cohort = _make_cohort(n=n, seed=seed)
    rng = np.random.default_rng(seed + 500)
    event = cohort["event"].to_numpy().astype(float)
    abeta = np.exp(rng.normal(6.9 - 0.25 * event, 0.35, size=n))
    covariates["abeta42"] = np.minimum(abeta, 1700.0)
    covariates["ttau"] = np.exp(rng.normal(5.5 + 0.2 * event, 0.4, size=n))
    covariates["ptau181"] = np.exp(rng.normal(3.1 + 0.2 * event, 0.45, size=n))
    covariates[_SATURATION_FLAG] = abeta > 1700.0
    # Missing values: imputed inside each train fold.
    for column, k in (("adas13", 3), ("faq", 2), ("ttau", 4), ("ptau181", 3)):
        rows = rng.choice(n, size=k, replace=False)
        covariates.loc[rows, column] = np.nan
    return covariates, cohort


def _data(n: int = 150, seed: int = 0) -> tuple[CohortData, pd.DataFrame, pd.DataFrame]:
    covariates, cohort = _clinical_cohort(n=n, seed=seed)
    time = cohort["time_to_event_days"].to_numpy()
    event = cohort["event"].to_numpy()
    data = make_cohort_data(
        cohort["RID"].to_numpy(),
        time,
        event,
        covariates,
        censor_time=time + 400.0 * event,
    )
    return data, covariates, cohort


def _splits(cohort: pd.DataFrame, seeds: tuple[int, ...] = (0, 7)) -> dict[int, Any]:
    return {
        rep: _make_splits(cohort, n_outer=3, n_inner=2, seed=seed)
        for rep, seed in enumerate(seeds, start=1)
    }


def _with(data: CohortData, **frames: pd.DataFrame) -> CohortData:
    """A copy of ``data`` with its labels and/or covariates replaced."""
    return CohortData(
        labels=frames.get("labels", data.labels),
        clinical=frames.get("clinical", data.clinical),
    )


def _coef(store: PredictionStore, name: str) -> pd.DataFrame:
    return pd.read_parquet(store.artifact_path(name, "coef"))


# -----------------------------------------------------------------------------
# The arms: definition, run and anti-leakage.
# -----------------------------------------------------------------------------


def test_clinical_arm_definitions() -> None:
    """The three covariate sets of the arms; the saturation flag is never used."""
    light, full, csf = (CLINICAL_ARMS[n] for n in _ARM_NAMES)
    assert _ARM_NAMES == ("clinical_light", "clinical_full", "clinical_csf")
    assert set(light.features) == {"age", "sex", "education", "apoe4"}
    assert full.features == CLINICAL_CONTINUOUS + CLINICAL_CATEGORICAL
    assert len(full.features) == 9 and not full.log and not light.log
    assert set(csf.features) == set(full.features) | set(CSF_BIOMARKERS)
    assert csf.log == CSF_BIOMARKERS == ("abeta42", "ttau", "ptau181")
    for spec in CLINICAL_ARMS.values():
        assert _SATURATION_FLAG not in spec.features
        arm = make_clinical_arm(spec.name, _ALPHAS)
        assert isinstance(arm, Arm) and arm.name == spec.name
        assert arm.uses_proteomics is False
        assert arm.config["alphas"] == list(_ALPHAS)
        json.dumps(arm.config)
    assert (
        make_clinical_arm("clinical_full", _ALPHAS).config
        != make_clinical_arm("clinical_csf", _ALPHAS).config
    )
    with pytest.raises(ValueError, match="Unknown clinical arm"):
        make_clinical_arm("clinical", _ALPHAS)
    for bad in ((), (1.0, 1.0), (0.0, 1.0), (float("nan"),)):
        with pytest.raises(ValueError):
            ClinicalCoxArm(full, bad)


@pytest.mark.parametrize("name", _ARM_NAMES)
def test_clinical_arm_runs(name: str, tmp_path: Path) -> None:
    """Each arm runs through the runner and fills its store."""
    data, _, cohort = _data()
    splits = _splits(cohort)
    store = _store(tmp_path)
    arm = make_clinical_arm(name, _ALPHAS)
    summary = run_nested_cv(
        arm,
        splits,
        [1, 2],
        data=data,
        store=store,
        options=_options(survival_times=_SURV_TIMES),
    )
    assert summary.n_units == 6 and summary.n_tune_calls == 6
    assert not any(summary.n_nan.values())

    predictions = read_predictions(store, name)
    assert (predictions["mask_id"] == NO_MASK).all()
    assert (predictions["seed"] == SEED_AVERAGE).all()
    assert (predictions.groupby("rep")["RID"].nunique() == data.n).all()
    assert len(predictions) == 2 * data.n
    assert np.isfinite(predictions["risk"]).all()

    surv = predictions[[f"surv_{int(t)}" for t in _SURV_TIMES]].to_numpy()
    assert ((surv >= 0.0) & (surv <= 1.0)).all()
    assert (np.diff(surv, axis=1) <= 1e-12).all()
    # Within a fold, a higher risk means a lower survival at every horizon.
    for _, fold in predictions.groupby(["rep", "outer_fold"]):
        order = np.argsort(fold["risk"].to_numpy(), kind="mergesort")
        assert (np.diff(fold["surv_730"].to_numpy()[order]) <= 1e-12).all()

    table = read_fold_table(store, name)
    assert len(table) == 6
    assert table["c_harrell"].between(0.0, 1.0).all()
    if name != "clinical_light":
        assert cw_from_fold_table(table) > 0.6
    for raw in table["params"]:
        params = json.loads(raw)
        assert params["alpha"] in _ALPHAS
        assert len(params["inner_c"]) == len(_ALPHAS)
        assert params["n_inner_failed"] == 0
        best = int(np.argmax(params["inner_c"]))
        assert params["alpha"] == _ALPHAS[best]

    # Every outer-train patient is predicted once by its inner models.
    inner = read_inner_predictions(store, name)
    n_inner = inner.groupby(["rep", "outer_fold"])["RID"].agg(["size", "nunique"])
    assert (n_inner["size"] == n_inner["nunique"]).all()
    assert n_inner["size"].tolist() == table["n_train"].tolist()

    coef = _coef(store, name)
    features = CLINICAL_ARMS[name].features
    assert len(coef) == 6 * len(features)
    assert set(coef["covariate"]) == set(features)
    assert set(coef.loc[coef["log"], "covariate"]) == set(CLINICAL_ARMS[name].log)
    assert np.isfinite(coef[["coef", "impute_value", "mean", "scale"]]).all().all()


@pytest.mark.parametrize("name", _ARM_NAMES)
def test_clinical_arm_no_leakage(name: str, tmp_path: Path) -> None:
    """Nothing of the outer test fold reaches tuning, the fit or the other
    test patients' predictions."""
    data, _, cohort = _data()
    splits = _splits(cohort, seeds=(3,))
    fold = splits[1][0]
    test_rids = [int(r) for r in fold["test_rids"]]
    features = list(CLINICAL_ARMS[name].features)
    numeric = [c for c in features if c != "sex"]
    rng = np.random.default_rng(11)

    def run(cohort_data: CohortData, where: str) -> PredictionStore:
        store = _store(tmp_path / where)
        run_nested_cv(
            make_clinical_arm(name, _ALPHAS),
            splits,
            [1],
            data=cohort_data,
            store=store,
            options=_options(survival_times=_SURV_TIMES),
            outer_folds=[0],
        )
        return store

    base = run(data, "base")

    # (1) Scramble the outcomes and every covariate of the test patients: the
    # tuning, the fitted state and the inner predictions must not move.
    labels = data.labels.copy()
    labels.loc[test_rids, "time"] = rng.uniform(30.0, 3000.0, size=len(test_rids))
    labels.loc[test_rids, "event"] = ~labels.loc[test_rids, "event"].to_numpy()
    clinical = data.clinical.astype({c: float for c in numeric})
    for column in numeric:
        clinical.loc[test_rids, column] = rng.uniform(1.0, 500.0, size=len(test_rids))
    scrambled = run(_with(data, labels=labels, clinical=clinical), "scrambled")
    assert_frame_equal(_coef(base, name), _coef(scrambled, name))
    assert (
        read_fold_table(base, name)["params"].tolist()
        == read_fold_table(scrambled, name)["params"].tolist()
    )
    assert_frame_equal(
        read_inner_predictions(base, name), read_inner_predictions(scrambled, name)
    )

    # (2) Scramble the test outcomes only: the predictions must not move.
    only_labels = run(_with(data, labels=labels), "labels")
    assert_frame_equal(
        read_predictions(base, name), read_predictions(only_labels, name)
    )

    # (3) Change one test patient's covariates: only that patient's
    # prediction may change (no statistic of the test fold is used).
    one = data.clinical.astype({c: float for c in numeric})
    for column in numeric:
        one.loc[test_rids[0], column] = float(one[column].max()) * 3.0
    changed = read_predictions(run(_with(data, clinical=one), "one"), name)
    reference = read_predictions(base, name)
    others = reference["RID"] != test_rids[0]
    assert_frame_equal(reference[others], changed[others])
    assert not np.isclose(
        reference.loc[~others, "risk"].item(), changed.loc[~others, "risk"].item()
    )


def test_clinical_full_matches_original_baseline(tmp_path: Path) -> None:
    """``clinical_full`` through the runner gives the risks, per-fold C and
    ridge strengths of ``run_clinical_baseline_cv`` (repetition 1, same alpha
    grid)."""
    data, covariates, cohort = _data()
    splits = _splits(cohort, seeds=(0,))
    options = _options(
        eval=EvalSettings(
            uno_tau_days=1461.0,
            auc_days={"auc_24": 24 * _MONTH_DAYS, "auc_36": 36 * _MONTH_DAYS},
        )
    )
    store = _store(tmp_path)
    run_nested_cv(
        make_clinical_arm("clinical_full", _ALPHAS),
        splits,
        [1],
        data=data,
        store=store,
        options=options,
    )
    reference = run_clinical_baseline_cv(
        covariates,
        cohort,
        splits[1],
        alphas=_ALPHAS,
        eval_times_months=(24, 36),
        n_boot=5,
    )
    risk = read_predictions(store, "clinical_full").set_index("RID")["risk"]
    oof = reference.oof.set_index("RID")["risk"]
    np.testing.assert_allclose(
        risk.loc[oof.index].to_numpy(), oof.to_numpy(), rtol=0, atol=1e-12
    )
    table = read_fold_table(store, "clinical_full")
    per_fold = reference.table[reference.table["fold"] != "aggregate"]
    np.testing.assert_allclose(
        table["c_harrell"], per_fold["c_index"].astype(float), atol=1e-12
    )
    np.testing.assert_allclose(
        table["auc_24"], per_fold["td_auc_24m"].astype(float), atol=1e-12
    )
    assert [json.loads(p)["alpha"] for p in table["params"]] == [
        s.best_alpha for s in reference.alpha_selections
    ]
    # The rank-pooled C of the stored predictions is the baseline loop's aggregate.
    pooled = pooled_vs_within(read_predictions(store, "clinical_full"), data.labels)
    aggregate = reference.table[reference.table["fold"] == "aggregate"]
    assert pooled["c_pooled"].item() == pytest.approx(
        float(aggregate["c_index"].item()), abs=1e-12
    )


# -----------------------------------------------------------------------------
# Model pieces: logs, Breslow survival, alpha selection.
# -----------------------------------------------------------------------------


def _xy(n: int = 120, seed: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    covariates, cohort = _clinical_cohort(n=n, seed=seed)
    y = make_structured_target(
        cohort["event"].to_numpy(), cohort["time_to_event_days"].to_numpy()
    )
    return covariates.set_index("RID"), y


def _csf_model(alpha: float = 1.0) -> ClinicalCoxBaseline:
    spec = CLINICAL_ARMS["clinical_csf"]
    return ClinicalCoxBaseline(
        alpha, continuous=spec.continuous, categorical=spec.categorical, log=spec.log
    )


def test_clinical_csf_log_covariates(tmp_path: Path) -> None:
    """The CSF biomarkers enter as logs, with train-fold statistics of the logs."""
    X, y = _xy()
    X_train, X_test = X.iloc[:90], X.iloc[90:]
    model = _csf_model().fit(X_train, y[:90])
    coef = model.coefficients().set_index("covariate")
    assert coef.loc[list(CSF_BIOMARKERS), "log"].all()
    assert not coef.loc[list(CLINICAL_CONTINUOUS), "log"].any()
    for column in CSF_BIOMARKERS:
        logs = np.log(X_train[column].astype(float))
        median = float(logs.median())
        filled = logs.fillna(median)
        assert coef.loc[column, "impute_value"] == pytest.approx(median, rel=1e-12)
        assert coef.loc[column, "mean"] == pytest.approx(filled.mean(), rel=1e-12)
        assert coef.loc[column, "scale"] == pytest.approx(filled.std(ddof=0), rel=1e-9)
    # Train-only: shifting the test fold moves no fitted statistic.
    shifted = X.copy()
    shifted.loc[X_test.index, "ttau"] = shifted.loc[X_test.index, "ttau"] * 50.0
    again = _csf_model().fit(shifted.iloc[:90], y[:90])
    assert_frame_equal(model.coefficients(), again.coefficients())

    # After the z-score the unit (and the base of the log) is irrelevant.
    rescaled = X.copy()
    rescaled["ptau181"] = rescaled["ptau181"] * 1000.0
    other_unit = _csf_model().fit(rescaled.iloc[:90], y[:90])
    np.testing.assert_allclose(
        other_unit.predict_risk(rescaled.iloc[90:]),
        model.predict_risk(X_test),
        rtol=0,
        atol=1e-9,
    )
    # Without the log the model is a different one.
    spec = CLINICAL_ARMS["clinical_csf"]
    raw = ClinicalCoxBaseline(
        1.0, continuous=spec.continuous, categorical=spec.categorical
    ).fit(X_train, y[:90])
    assert not np.allclose(raw.predict_risk(X_test), model.predict_risk(X_test))

    bad = X_train.copy()
    bad.iloc[:2, bad.columns.get_loc("abeta42")] = [0.0, -3.0]
    with pytest.raises(ValueError, match="abeta42: 2 values are not positive"):
        _csf_model().fit(bad, y[:90])
    with pytest.raises(ValueError, match="must be continuous covariates"):
        ClinicalCoxBaseline(1.0, log=("sex",))
    with pytest.raises(ValueError, match="listed twice"):
        ClinicalCoxBaseline(1.0, continuous=("age", "age"), categorical=("sex",))
    with pytest.raises(RuntimeError, match="before fit"):
        _csf_model().coefficients()
    # A schema problem surfaces in tune instead of counting as a failed fold.
    data, _, cohort = _data()
    splits = _splits(cohort, seeds=(0,))
    broken = data.clinical.copy()
    broken.loc[splits[1][0]["train_rids"][:3], "ttau"] = -1.0
    with pytest.raises(ValueError, match="ttau: 3 values are not positive"):
        run_nested_cv(
            make_clinical_arm("clinical_csf", _ALPHAS),
            splits,
            [1],
            data=_with(data, clinical=broken),
            store=_store(tmp_path),
            options=_options(),
        )
    assert not (tmp_path / "predictions").exists()


def test_breslow_survival_matches_sksurv() -> None:
    """Our evaluation of the Breslow survival equals scikit-survival's."""
    X, y = _xy()
    model = ClinicalCoxBaseline(1.0).fit(X.iloc[:90], y[:90])
    X_test = X.iloc[90:]
    cox = model._pipeline.named_steps["cox"]  # noqa: SLF001
    train_times = cox.unique_times_
    grid = np.unique(
        np.concatenate(
            [
                np.quantile(train_times, [0.1, 0.33, 0.5, 0.9]),
                train_times[[0, 5, -1]],  # exactly on a step
                train_times[[3, 10]] + 0.5,  # between two steps
            ]
        )
    )
    ours = model.predict_survival(X_test, list(grid))
    assert ours.shape == (len(X_test), len(grid))
    step_functions = cox.predict_survival_function(
        model._pipeline.named_steps["pre"].transform(  # noqa: SLF001
            model._encode(X_test)  # noqa: SLF001
        )
    )
    theirs = np.vstack([fn(grid) for fn in step_functions])
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)
    assert (np.diff(ours, axis=1) <= 0).all()

    # Before the first train time nobody has had the event.
    early = model.predict_survival(X_test, [0.0, float(train_times[0]) / 2.0])
    np.testing.assert_array_equal(early, np.ones((len(X_test), 2)))
    with pytest.raises(ValueError, match="beyond the last train time"):
        model.predict_survival(X_test, [float(train_times[-1]) + 1.0])
    with pytest.raises(RuntimeError, match="before fit"):
        ClinicalCoxBaseline(1.0).predict_survival(X_test, [100.0])

    # An extreme linear predictor gives the limits 0 and 1, not NaN.
    limit = breslow_survival([10.0, 20.0], [0.1, 0.3], [5000.0, -5000.0], [5, 15])
    np.testing.assert_array_equal(limit, [[1.0, 0.0], [1.0, 1.0]])

    # A hand case: H0 = 0.1 from day 10, 0.3 from day 20.
    surv = breslow_survival(
        [10.0, 20.0], [0.1, 0.3], [0.0, np.log(2.0)], [5, 10, 15, 20]
    )
    expected = np.exp(-np.outer([1.0, 2.0], [0.0, 0.1, 0.1, 0.3]))
    np.testing.assert_allclose(surv, expected, rtol=0, atol=1e-15)
    for args in (
        ([10.0, 10.0], [0.1, 0.3], [0.0], [5.0]),
        ([10.0, 20.0], [0.3, 0.1], [0.0], [5.0]),
        ([10.0, 20.0], [0.1, 0.3], [0.0], [-1.0]),
        ([10.0], [0.1, 0.3], [0.0], [5.0]),
    ):
        with pytest.raises(ValueError):
            breslow_survival(*args)


def test_alpha_selection_rule() -> None:
    """Mean of the estimable folds; first alpha on ties and when none scores."""
    nan = float("nan")
    assert score_alpha(2.0, [0.7, nan, 0.9]).mean_cindex == pytest.approx(0.8)
    assert np.isnan(score_alpha(2.0, [nan, nan]).mean_cindex)

    def scores(*means: float) -> list[AlphaScore]:
        return [score_alpha(float(k + 1), [m]) for k, m in enumerate(means)]

    assert best_alpha(scores(0.6, 0.8, 0.7)) == 2.0
    assert best_alpha(scores(0.8, 0.8, 0.7)) == 1.0  # tie: the first
    assert best_alpha(scores(nan, 0.6, nan)) == 2.0
    assert best_alpha(scores(nan, nan)) == 1.0  # documented fallback
    with pytest.raises(ValueError, match="No candidate"):
        best_alpha([])


def test_arm_tune_matches_select_ridge_alpha(tmp_path: Path) -> None:
    """The arm chooses, fold by fold, what ``select_ridge_alpha`` chooses."""
    data, covariates, cohort = _data(seed=4)
    splits = _splits(cohort, seeds=(4,))
    store = _store(tmp_path)
    run_nested_cv(
        make_clinical_arm("clinical_full", _ALPHAS),
        splits,
        [1],
        data=data,
        store=store,
        options=_options(),
    )
    table = read_fold_table(store, "clinical_full")
    X = covariates.set_index("RID")
    y = make_structured_target(
        cohort["event"].to_numpy(), cohort["time_to_event_days"].to_numpy()
    )
    for fold, raw in zip(splits[1], table["params"], strict=True):
        pos = X.index.get_indexer(fold["train_rids"])
        selection = select_ridge_alpha(
            X.iloc[pos], y[pos], fold["inner_folds"], _ALPHAS
        )
        params = json.loads(raw)
        assert params["alpha"] == selection.best_alpha
        np.testing.assert_allclose(
            params["inner_c"], [s.mean_cindex for s in selection.scores], atol=1e-12
        )


# -----------------------------------------------------------------------------
# Summaries of a store.
# -----------------------------------------------------------------------------


def test_summarize_fold_table() -> None:
    table = pd.DataFrame(
        {
            "rep": [1, 1, 2, 2],
            "outer_fold": [0, 1, 0, 1],
            "mask_id": ["none"] * 4,
            "c_harrell": [0.8, 0.6, 0.7, 0.9],
            "n_concordant": [80.0, 30.0, 70.0, 180.0],
            "n_comparable": [100, 50, 100, 200],
            "uno_c": [0.8, 0.7, np.nan, 0.9],
            "auc_24": [0.9, 0.8, 0.7, 0.6],
            "auc_36": [0.5, 0.6, 0.7, 0.8],
        }
    )
    summary = summarize_fold_table(table)
    assert list(summary.columns) == list(FOLD_SUMMARY_COLUMNS)
    assert summary["rep"].tolist() == ["1", "2", ALL_REPS]
    by_rep = summary.set_index("rep")
    assert by_rep.loc["1", "c_w"] == pytest.approx(110 / 150)
    assert by_rep.loc["2", "c_w"] == pytest.approx(250 / 300)
    assert by_rep.loc[ALL_REPS, "c_w"] == pytest.approx(360 / 450)
    assert by_rep.loc[ALL_REPS, "c_w"] == pytest.approx(cw_from_fold_table(table))
    # C_w weights the folds by their pairs; the plain mean does not.
    assert by_rep.loc["1", "c_fold_mean"] == pytest.approx(0.7)
    assert by_rep.loc[ALL_REPS, "c_fold_min"] == 0.6
    assert by_rep.loc[ALL_REPS, "c_fold_max"] == 0.9
    assert by_rep.loc[ALL_REPS, "n_folds"] == 4
    assert by_rep.loc[ALL_REPS, "n_comparable"] == 450
    # A metric that could not be estimated is left out of its mean and counted.
    assert by_rep.loc["2", "uno_c"] == pytest.approx(0.9)
    assert by_rep.loc[ALL_REPS, "uno_c"] == pytest.approx(0.8)
    assert by_rep["n_not_estimable"].tolist() == [0, 1, 1]
    assert by_rep.loc[ALL_REPS, "auc_24"] == pytest.approx(0.75)

    two_masks = pd.concat([table, table.assign(mask_id="perm_s0001")])
    assert len(summarize_fold_table(two_masks)) == 6
    with pytest.raises(ValueError, match="repeats 4 folds"):
        summarize_fold_table(pd.concat([table, table]))
    with pytest.raises(ValueError, match="empty"):
        summarize_fold_table(table.iloc[:0])
    with pytest.raises(ValueError, match="no comparable pair"):
        summarize_fold_table(table.assign(n_comparable=0))


def test_pooled_vs_within() -> None:
    """C_pooled = share · C_w + (1 − share) · C_between, and only the pooled C
    depends on the scale of each fold."""
    rng = np.random.default_rng(3)
    n = 120
    rids = np.arange(1, n + 1)
    time = rng.uniform(100.0, 3000.0, size=n).round()
    event = rng.random(n) < 0.5
    signal = -time / 1000.0 + rng.normal(0.0, 0.8, size=n)
    labels = pd.DataFrame({"time": time, "event": event}, index=pd.Index(rids))
    labels.index.name = "RID"
    fold = np.arange(n) % 4
    predictions = pd.DataFrame(
        {"rep": 1, "outer_fold": fold, "RID": rids, "risk": signal}
    )
    y = make_structured_target(event, time)

    out = pooled_vs_within(predictions, labels)
    assert list(out.columns) == list(POOLED_COLUMNS)
    row = out.iloc[0]
    assert row["n_patients"] == n and row["n_folds"] == 4
    assert row["c_pooled"] == pytest.approx(concordance(y, signal), abs=1e-12)
    assert row["c_w"] == pytest.approx(
        within_fold_concordance(time, event, signal, fold), abs=1e-12
    )
    share = row["share_within"]
    assert share == row["n_comparable_within"] / row["n_comparable_pooled"]
    assert 0.2 < share < 0.3  # about a quarter of the pairs with four folds
    assert row["c_pooled"] == pytest.approx(
        share * row["c_w"] + (1.0 - share) * row["c_between"], abs=1e-12
    )

    # Each fold on its own scale: C_w does not move, the pooled C does.
    shifted = predictions.assign(risk=signal + 100.0 * fold)
    moved = pooled_vs_within(shifted, labels).iloc[0]
    assert moved["c_w"] == pytest.approx(row["c_w"], abs=1e-12)
    assert abs(moved["c_pooled"] - row["c_pooled"]) > 0.05
    assert abs(moved["c_between"] - 0.5) < 0.1

    # The scale diagnostics: standardizing inside each fold undoes a
    # fold-specific shift and shrinkage, and the sd ratio reports the latter.
    fold_sd = predictions.groupby("outer_fold")["risk"].std(ddof=0)
    assert row["risk_sd_ratio"] == pytest.approx(fold_sd.max() / fold_sd.min())
    shrunk = predictions.assign(risk=(signal - 7.0 * fold) / (1.0 + 9.0 * fold))
    compressed = pooled_vs_within(shrunk, labels).iloc[0]
    assert compressed["c_w"] == pytest.approx(row["c_w"], abs=1e-12)
    assert abs(compressed["c_pooled"] - row["c_pooled"]) > 0.005
    assert compressed["risk_sd_ratio"] > 20.0
    assert compressed["c_pooled_scaled"] == pytest.approx(
        row["c_pooled_scaled"], abs=1e-12
    )
    assert abs(row["c_pooled_scaled"] - row["c_w"]) < 0.03
    constant = predictions.assign(risk=np.where(fold == 0, 1.0, signal))
    flat = pooled_vs_within(constant, labels).iloc[0]
    assert np.isnan(flat["risk_sd_ratio"]) and np.isfinite(flat["c_pooled_scaled"])

    # Two repetitions are summarized apart; a single fold has no between pairs.
    both = pd.concat([predictions, shifted.assign(rep=2)])
    assert pooled_vs_within(both, labels)["rep"].tolist() == [1, 2]
    single = pooled_vs_within(predictions.assign(outer_fold=0), labels).iloc[0]
    assert single["share_within"] == 1.0 and np.isnan(single["c_between"])
    assert single["c_w"] == pytest.approx(single["c_pooled"], abs=1e-12)

    with pytest.raises(ValueError, match=f"{n} predictions repeat a patient"):
        pooled_vs_within(pd.concat([predictions, predictions]), labels)
    with pytest.raises(ValueError, match="5 predictions are for patients without"):
        pooled_vs_within(predictions, labels.iloc[5:])
    with pytest.raises(ValueError, match="No predictions"):
        pooled_vs_within(predictions.iloc[:0], labels)


# -----------------------------------------------------------------------------
# The script on a synthetic project.
# -----------------------------------------------------------------------------


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the script as a module (registered only for this test)."""
    spec = importlib.util.spec_from_file_location("train_baselines_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _synthetic_project(root: Path) -> tuple[DictConfig, pd.DataFrame]:
    """Files of a 339-patient project and its config; returns the covariates."""
    n = EXPECTED_COHORT_N
    covariates, cohort = _clinical_cohort(n=n, seed=21)
    rng = np.random.default_rng(8)
    rids = np.sort(rng.choice(np.arange(700_000, 800_000), size=n, replace=False))
    covariates["RID"] = rids
    cohort["RID"] = rids
    time = cohort["time_to_event_days"].to_numpy()
    event = cohort["event"].to_numpy().astype(bool)
    interim = root / "data" / "interim"
    processed = root / "data" / "processed"
    for directory in (interim, processed):
        directory.mkdir(parents=True)
    covariates.to_parquet(interim / "covariates_baseline.parquet")
    cohort.to_parquet(interim / "cohort.parquet")
    pd.DataFrame(
        {
            "RID": rids,
            "c_last_visit_days": time + 100.0 * event,
            "c_phase_end_days": time + 500.0 * event,
            "c_data_end_days": time + 900.0 * event,
        }
    ).to_parquet(interim / "converter_followup.parquet")
    pd.DataFrame(
        {
            "RID": rids,
            "measure": "cdrsb",
            "window_years": 4.0,
            "slope": rng.normal(0.3, 0.5, size=n),
            "valid": True,
            "in_main_cohort": True,
        }
    ).to_parquet(interim / "decline_slopes.parquet")
    strat = pd.DataFrame(
        {
            "event": event.astype(int),
            "APOE4_carrier": (covariates["apoe4"].to_numpy() > 0).astype(int),
        },
        index=pd.Index(rids.astype(np.int64), name="RID"),
    )
    for rep, folds in make_repeated_splits(
        strat, _SPLIT_SEEDS, n_outer=5, n_inner=3
    ).items():
        file_name = "cv_splits.pkl" if rep == 1 else f"cv_splits_rep{rep}.pkl"
        (processed / file_name).write_bytes(serialize_splits(folds))

    reports = root / "reports"
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "splits": {
                "n_outer": 5,
                "n_inner": 3,
                "strat": "event_x_apoe4_carrier",
                "repeated": {"seeds": list(_SPLIT_SEEDS), "sha256": None},
            },
            "preregistration": {"g0_passed": False},
            "nested_cv": {
                "n_jobs": 1,
                "threads_per_worker": 1,
                "converter_censoring": "data_end",
                "uno_tau_days": 1461,
                "auc_days": {"auc_24": 730, "auc_36": 1095},
                "survival_times_days": [365, 730, 1095, 1461],
                "store_inner_predictions": True,
                "use_fold_cache": False,
            },
            "data": {
                "outputs": {
                    "cohort_parquet": str(interim / "cohort.parquet"),
                    "covariates_parquet": str(interim / "covariates_baseline.parquet"),
                    "converter_followup_parquet": str(
                        interim / "converter_followup.parquet"
                    ),
                    "decline_slopes_parquet": str(interim / "decline_slopes.parquet"),
                    "cv_splits_pkl": str(processed / "cv_splits.pkl"),
                    "cv_splits_rep_pkl": str(processed / "cv_splits_rep{rep}.pkl"),
                    "fold_cache_dir": str(interim / "folds"),
                    "predictions_dir": str(processed / "predictions"),
                    "fold_tables_dir": str(reports / "tables" / "folds"),
                    "nested_cv_checkpoint_dir": str(interim / "checkpoints"),
                }
            },
            "baseline": {
                "model": "clinical_full",
                "ridge_alphas": [1.0, 10.0, 100.0],
                "reps": [1, 2],
                "store_mode": "merge",
                "max_missing": {"abeta42": 0},
                "outputs": {
                    "clinical_table": str(reports / "tables" / "baseline_clinical.csv"),
                    "arm_log": str(reports / "logs" / "baseline_{arm}.txt"),
                    "cw_table": str(reports / "tables" / "baseline_clinical_cw.csv"),
                    "cw_tex": str(reports / "tables" / "baseline_clinical_cw.tex"),
                    "cw_log": str(reports / "logs" / "baseline_clinical_cw.txt"),
                },
            },
        }
    )
    return cfg, covariates


def test_train_baselines_script_clinical_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script runs the arms, rebuilds the C_w table from the stores that
    are current, and writes aggregates only."""
    script = _load_script(monkeypatch)
    cfg, covariates = _synthetic_project(tmp_path)
    outputs = cfg.baseline.outputs
    cw_path = Path(outputs.cw_table)

    script.run_clinical_arm(cfg, "clinical_full")
    first = pd.read_csv(cw_path, dtype={"rep": str})
    assert list(first.columns) == list(script.CW_TABLE_COLUMNS)
    assert first["arm"].unique().tolist() == ["clinical_full"]
    assert first["rep"].tolist() == ["1", "2", ALL_REPS]

    script.run_clinical_arm(cfg, "clinical_light")
    script.run_clinical_arm(cfg, "clinical_csf")
    table = pd.read_csv(cw_path, dtype={"rep": str})
    assert table["arm"].unique().tolist() == list(_ARM_NAMES)
    assert table.groupby("arm")["n_covariates"].first().to_dict() == {
        "clinical_light": 4,
        "clinical_full": 9,
        "clinical_csf": 12,
    }
    store = PredictionStore(
        Path(cfg.data.outputs.predictions_dir), Path(cfg.data.outputs.fold_tables_dir)
    )
    for name in _ARM_NAMES:
        folds = read_fold_table(store, name)
        assert len(folds) == 10
        rows = table[table["arm"] == name].set_index("rep")
        assert rows.loc[ALL_REPS, "c_w"] == pytest.approx(
            cw_from_fold_table(folds), abs=1e-12
        )
        for rep in (1, 2):
            assert rows.loc[str(rep), "c_w"] == pytest.approx(
                cw_from_fold_table(folds[folds["rep"] == rep]), abs=1e-12
            )
            share = rows.loc[str(rep), "share_within"]
            assert rows.loc[str(rep), "c_pooled"] == pytest.approx(
                share * rows.loc[str(rep), "c_w"]
                + (1.0 - share) * rows.loc[str(rep), "c_between"],
                abs=1e-12,
            )
        # Pooling is undefined across repetitions.
        assert np.isnan(rows.loc[ALL_REPS, "c_pooled"])
        assert rows.loc[ALL_REPS, "n_folds"] == 10
        assert rows["n_not_estimable"].sum() == 0
        assert Path(str(outputs.arm_log).format(arm=name)).exists()

    tex = Path(outputs.cw_tex).read_text(encoding="utf-8")
    assert tex.count("\\\\") == 4 and "Completo + LCR" in tex
    assert "." not in tex.split("\\hline")[2]  # decimal comma in the body

    # Aggregates only: no RID in any log or table.
    written = [
        *(Path(str(outputs.arm_log).format(arm=name)) for name in _ARM_NAMES),
        Path(outputs.cw_log),
        Path(outputs.cw_tex),
        cw_path,
        *(store.fold_table_path(name) for name in _ARM_NAMES),
    ]
    rids = {str(int(r)) for r in covariates["RID"]}
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert not text.count("\r"), path.name
        tokens = set(text.replace(",", " ").replace("[", " ").replace("]", " ").split())
        assert not rids & tokens, f"{path.name} contains patient identifiers"
    log = Path(outputs.cw_log).read_text(encoding="utf-8")
    assert "C_pooled = share * C_w + (1 - share) * C_between" in log
    assert log.count("C pooled scaled - C_w:") == 3
    by_rep = table[table["rep"] != ALL_REPS]
    assert by_rep["c_pooled_scaled"].between(0.0, 1.0).all()
    assert (by_rep["risk_sd_ratio"] >= 1.0).all()
    full_log = Path(str(outputs.arm_log).format(arm="clinical_full")).read_text(
        encoding="utf-8"
    )
    assert "Original baseline table not found" in full_log
    csf_log = Path(str(outputs.arm_log).format(arm="clinical_csf")).read_text(
        encoding="utf-8"
    )
    n_flagged = int(covariates[_SATURATION_FLAG].sum())
    assert f"(flagged): {n_flagged}; the flag is not a" in csf_log
    assert "ttau            : 4" in csf_log

    # A missing Abeta42 (the ADR-0010 table by mistake) stops clinical_csf
    # before anything is fitted; the other arms do not read that column.
    poisoned = covariates.copy()
    poisoned.loc[poisoned.index[:7], "abeta42"] = np.nan
    poisoned.to_parquet(cfg.data.outputs.covariates_parquet)
    with pytest.raises(ValueError, match=r"'abeta42': \(7, 0\)"):
        script.run_clinical_arm(cfg, "clinical_csf")
    # The data changed: merging into the old store is refused, and after a
    # replace the table keeps only the arms written with the current data.
    with pytest.raises(ValueError, match="another configuration"):
        script.run_clinical_arm(cfg, "clinical_light")
    cfg.baseline.store_mode = "replace"
    script.run_clinical_arm(cfg, "clinical_light")
    assert pd.read_csv(cw_path)["arm"].unique().tolist() == ["clinical_light"]
    assert "Arms left out" in Path(outputs.cw_log).read_text(encoding="utf-8")
    cfg.baseline.store_mode = "sometimes"
    with pytest.raises(ValueError, match="store_mode"):
        script.run_clinical_arm(cfg, "clinical_light")


# -----------------------------------------------------------------------------
# Real cohort (skipped without the data; counts and aggregates only).
# -----------------------------------------------------------------------------


def test_real_clinical_full_matches_original_baseline(tmp_path: Path) -> None:
    """On the real cohort, repetition 1: the risks of ``clinical_full`` through
    the runner equal those of the clinical baseline loop with the same alpha
    grid."""
    cfg = _real_cfg()
    data = load_cohort_data(cfg, with_proteomics=False)
    splits = load_repeated_splits(cfg)
    store = _store(tmp_path)
    run_nested_cv(
        make_clinical_arm("clinical_full", _BASELINE_ALPHAS),
        splits,
        [1],
        data=data,
        store=store,
        options=replace(runner_options_from_config(cfg), fold_cache_root=None),
    )
    cohort = data.labels.rename(columns={"time": "time_to_event_days"})
    reference = run_clinical_baseline_cv(
        data.clinical, cohort, splits[1], alphas=_BASELINE_ALPHAS, n_boot=5
    )
    risk = read_predictions(store, "clinical_full").set_index("RID")["risk"]
    oof = reference.oof.set_index("RID")["risk"]
    gap = float(np.abs(risk.loc[oof.index].to_numpy() - oof.to_numpy()).max())
    assert gap <= 1e-9, f"max |risk difference| {gap:.2e}"
    assert len(risk) == 339


def test_real_clinical_arms_outputs() -> None:
    """The written fold and C_w tables of the three arms (aggregates only)."""
    needed = [*_FOLD_TABLES.values(), _CW_TABLE, _BASELINE_TABLE]
    if not all(path.exists() for path in needed):
        pytest.skip("Clinical fold tables or baseline tables not present.")
    store = PredictionStore(_ROOT / "unused", _ROOT / "reports" / "tables" / "folds")
    cw = pd.read_csv(_CW_TABLE, dtype={"rep": str})
    assert cw["arm"].unique().tolist() == list(_ARM_NAMES)
    assert len(cw) == 3 * 6
    assert cw["n_not_estimable"].sum() == 0
    for name in _ARM_NAMES:
        folds = read_fold_table(store, name)
        assert len(folds) == 25
        assert sorted(folds["rep"].unique()) == [1, 2, 3, 4, 5]
        assert set(folds["n_test"]) == {67, 68}
        assert (folds.groupby("rep")["n_test"].sum() == 339).all()
        assert (folds.groupby("rep")["n_events"].sum() == 170).all()
        assert folds[["c_harrell", "uno_c", "auc_24", "auc_36"]].notna().all().all()
        rows = cw[cw["arm"] == name].set_index("rep")
        assert rows.loc[ALL_REPS, "n_folds"] == 25
        assert rows.loc[ALL_REPS, "c_w"] == pytest.approx(
            cw_from_fold_table(folds), abs=1e-12
        )
        for rep in range(1, 6):
            assert rows.loc[str(rep), "c_w"] == pytest.approx(
                cw_from_fold_table(folds[folds["rep"] == rep]), abs=1e-12
            )

    # clinical_full, repetition 1, is the clinical baseline model fold by fold.
    original = pd.read_csv(_BASELINE_TABLE)
    is_aggregate = original["fold"].astype(str) == "aggregate"
    full = read_fold_table(store, "clinical_full")
    rep1 = full[full["rep"] == 1].sort_values("outer_fold")
    np.testing.assert_allclose(
        rep1["c_harrell"],
        original.loc[~is_aggregate, "c_index"].astype(float),
        rtol=0,
        atol=1e-9,
    )
    assert [json.loads(p)["alpha"] for p in rep1["params"]] == original.loc[
        ~is_aggregate, "best_alpha"
    ].astype(float).tolist()
    row = cw[(cw["arm"] == "clinical_full") & (cw["rep"] == "1")].iloc[0]
    aggregate = float(original.loc[is_aggregate, "c_index"].iloc[0])
    assert row["c_pooled"] == pytest.approx(aggregate, abs=1e-9)
    # C_w of repetition 1 lands close to the rank-pooled 0.804.
    assert abs(row["c_w"] - 0.804) < 0.02
