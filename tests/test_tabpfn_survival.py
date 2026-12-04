"""Tests for the interval table and survival curves (ADR-0023).

Synthetic data, plus one test on the real cohort's outcomes and splits (no
proteome; counts only) that skips without the files.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from scipy import stats
from sklearn.linear_model import LogisticRegression

from tfm.evaluation.metrics import concordance, make_structured_target
from tfm.models.tabpfn_local import clip_fraction as clip_fraction_35
from tfm.models.tabpfn_survival import (
    DAYS_PER_YEAR,
    INDEX_COLUMNS,
    N_INTERVALS,
    TIME_COLUMN,
    IntervalTable,
    boundary_horizons,
    build_boundary_tables,
    build_interval_table,
    interval_boundaries,
    predict_at,
    risk_from_survival,
    survival_from_probs,
    years_from_days,
)
from tfm.training.nested_cv import FoldData

_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _hand_cohort() -> dict[str, Any]:
    """Seven patients around the boundaries 200, 500, 800 and 1,000 days."""
    X = pd.DataFrame(
        {"a": np.arange(7, dtype=np.float32), "b": -np.arange(7, dtype=np.float32)},
        index=pd.Index([11, 12, 13, 14, 15, 16, 17], name="RID"),
    )
    time = np.array([100.0, 400.0, 800.0, 50.0, 500.0, 900.0, 650.0])
    event = np.array([True, True, False, False, True, False, True])
    censor = np.array([np.inf, 900.0, 800.0, 50.0, 500.0, 900.0, 650.0])
    return {
        "X": X,
        "time": time,
        "event": event,
        "censor_time": censor,
        "boundaries": np.array([200.0, 500.0, 800.0, 1000.0]),
    }


def _synthetic_cohort(
    n: int, p: int, seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exponential event times driven by 5 of ``p`` features; uniform censoring.

    Converters get an administrative C_i at the end of the study (as the
    main censoring rule), the censored C_i = T_i.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = np.zeros(p)
    beta[:5] = [0.9, -0.7, 0.6, 0.5, -0.4]
    lp = X @ beta
    event_time = rng.exponential(900.0 * np.exp(-lp))
    dropout = rng.uniform(300.0, 2500.0, n)
    event = event_time <= dropout
    time = np.where(event, event_time, dropout)
    time = np.maximum(np.round(time), 1.0)
    censor = np.where(event, 3000.0, time)
    frame = pd.DataFrame(X.astype(np.float32), columns=[f"p{j:03d}" for j in range(p)])
    return frame, time, event, censor, lp


class _FixedModel:
    """``predict_proba`` = logistic of 2·t_years + feature ``a``, classes [1, 0]."""

    classes_ = np.array([1, 0])

    def __init__(self) -> None:
        self.seen: list[pd.DataFrame] = []

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.seen.append(X)
        z = 2.0 * X[TIME_COLUMN].to_numpy(np.float64) + X["a"].to_numpy(np.float64)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([p1, 1.0 - p1])


# -----------------------------------------------------------------------------
# Core tests.
# -----------------------------------------------------------------------------


def test_interval_table_censoring_rule() -> None:
    """A row (i, k) exists iff t_k < C_i; its label is 1(T_i ≤ t_k)."""
    c = _hand_cohort()
    table = build_interval_table(
        c["X"], c["time"], c["event"], c["censor_time"], c["boundaries"]
    )
    assert isinstance(table, IntervalTable)
    rows = list(
        zip(
            table.index["patient"].tolist(),
            table.index["boundary"].tolist(),
            table.y.tolist(),
            strict=True,
        )
    )
    expected = [
        # 0: converter at 100, C = ∞: every boundary, label 1 throughout.
        (0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1),
        # 1: converter at 400 with C = 900: rows at 200, 500, 800 only.
        (1, 1, 0), (1, 2, 1), (1, 3, 1),
        # 2: censored at 800, exactly a boundary: no row at 800 (strict <).
        (2, 1, 0), (2, 2, 0),
        # 3: censored at 50, before the first boundary: no row at all.
        # 4: converter at 500 = t_2 and C = 500: row at 200 only, label 0.
        (4, 1, 0),
        # 5: censored at 900: rows at 200, 500, 800, all negatives.
        (5, 1, 0), (5, 2, 0), (5, 3, 0),
        # 6: converter at 650 with C = 650 (no visit after converting).
        (6, 1, 0), (6, 2, 0),
    ]  # fmt: skip
    assert rows == expected
    assert table.index["t_days"].tolist() == [
        c["boundaries"][b - 1] for _, b, _ in expected
    ]
    # Converter exactly at a boundary with C beyond it: label 1 there.
    edge = build_interval_table(
        c["X"].iloc[:1], [500.0], [True], [600.0], c["boundaries"]
    )
    assert edge.y.tolist() == [0, 1]


def test_interval_boundaries_use_train_only() -> None:
    """Boundaries are a function of the train event times and nothing else."""
    _, time, event, censor, _ = _synthetic_cohort(300, 6, seed=3)
    train = np.arange(300) < 240
    bounds = interval_boundaries(time[train & event])
    probs = [0.2, 0.4, 0.6, 0.8]
    assert np.array_equal(bounds, np.quantile(time[train & event], probs))

    # Through a runner train fold: the same, and the evaluation patients
    # (whatever their outcomes) and the censored times never enter.
    def fold(t: np.ndarray, e: np.ndarray, rows: np.ndarray) -> FoldData:
        return FoldData(
            rep=1,
            outer=0,
            inner=None,
            role="train",
            rids=tuple(int(r) for r in np.flatnonzero(rows)),
            clinical=pd.DataFrame(index=np.flatnonzero(rows)),
            time=t[rows],
            event=e[rows],
            censor_time=censor[rows],
        )

    assert boundary_horizons(fold(time, event, train)) == tuple(bounds)
    rng = np.random.default_rng(0)
    other_time = time.copy()
    other_event = event.copy()
    other_time[~train] = rng.uniform(1.0, 5000.0, int((~train).sum()))
    other_event[~train] = rng.random(int((~train).sum())) < 0.9
    other_time[train & ~event] *= 3.0  # censored train times do not count
    assert boundary_horizons(fold(other_time, other_event, train)) == tuple(bounds)
    everyone = interval_boundaries(other_time[other_event])
    assert not np.allclose(everyone, bounds)

    # The table of a train fold needs only that fold: built from its rows
    # alone, it equals the rows of those patients in a table of everyone.
    X = pd.DataFrame({"x": np.arange(300, dtype=np.float64)})
    alone = build_interval_table(
        X[train], time[train], event[train], censor[train], bounds
    )
    full = build_interval_table(X, time, event, censor, bounds)
    keep = full.index["patient"].to_numpy() < 240
    assert np.array_equal(alone.y, full.y[keep])
    assert alone.X.equals(full.X[keep].reset_index(drop=True))

    blinded = fold(time, event, train).without_outcomes()
    with pytest.raises(ValueError, match="outcomes"):
        boundary_horizons(blinded)


def test_survival_curve_monotone() -> None:
    """Ŝ is non-increasing, below 1 − p̂, and equal to it where p̂ is monotone."""
    rng = np.random.default_rng(1)
    p = rng.uniform(0.0, 1.0, (500, 4))
    S, frac = survival_from_probs(p)
    assert S.shape == p.shape
    assert bool((np.diff(S, axis=1) <= 0).all())
    assert bool((S <= 1.0 - p + 1e-15).all())
    assert np.array_equal(S[:, 0], 1.0 - p[:, 0])
    changed = np.maximum.accumulate(p, axis=1) > p
    assert frac == pytest.approx(changed.mean(), abs=0)
    assert frac == pytest.approx(clip_fraction_35(p.ravel(), 4), abs=0)
    assert frac <= 3 / 4

    monotone = np.sort(p, axis=1)
    S_m, frac_m = survival_from_probs(monotone)
    assert np.array_equal(S_m, 1.0 - monotone) and frac_m == 0.0

    hand, frac_h = survival_from_probs([[0.1, 0.3, 0.2, 0.5], [0.4, 0.2, 0.2, 0.1]])
    assert np.allclose(hand, [[0.9, 0.7, 0.7, 0.5], [0.6, 0.6, 0.6, 0.6]])
    assert frac_h == pytest.approx(4 / 8)


def test_censored_rows_are_missing_not_negative() -> None:
    """After C_i a censored patient has no row, never a 0 label."""
    _, time, event, censor, _ = _synthetic_cohort(400, 6, seed=5)
    X = pd.DataFrame({"x": np.zeros(400)})
    bounds = interval_boundaries(time[event])
    table = build_interval_table(X, time, event, censor, bounds)
    patient = table.index["patient"].to_numpy()
    t_days = table.index["t_days"].to_numpy()

    # Every censored row lies strictly before the patient's censoring.
    cens_rows = ~event[patient]
    assert bool((t_days[cens_rows] < time[patient[cens_rows]]).all())
    assert bool((table.y[cens_rows] == 0).all())
    # Censored patients with boundaries at or after their censoring exist,
    # and none of those (patient, boundary) pairs has a row.
    n_unseen = int(((bounds[None, :] >= time[:, None]) & ~event[:, None]).sum())
    assert n_unseen > 0
    assert len(table.y) == int((bounds[None, :] < censor[:, None]).sum())
    # A table that wrongly counted them as negatives would be larger.
    naive_negatives = int((~event).sum()) * len(bounds)
    assert int(cens_rows.sum()) < naive_negatives
    # Positives come only from converters, at boundaries ≥ their event time.
    pos = table.y == 1
    assert bool(event[patient[pos]].all())
    assert bool((t_days[pos] >= time[patient[pos]]).all())
    # The per-boundary tables follow the same rule.
    for tab, t_k in zip(
        build_boundary_tables(X, time, event, censor, bounds), bounds, strict=True
    ):
        rows = tab.index["patient"].to_numpy()
        assert bool((censor[rows] > t_k).all())
        assert set(np.flatnonzero(censor > t_k)) == set(rows.tolist())


# -----------------------------------------------------------------------------
# Further tests.
# -----------------------------------------------------------------------------


def test_interval_boundaries_values_and_errors() -> None:
    times = np.array([30.0, 100, 180, 365, 400, 700, 731, 900, 1200, 1500])
    assert np.array_equal(
        interval_boundaries(times), np.quantile(times, [0.2, 0.4, 0.6, 0.8])
    )
    assert interval_boundaries(times).dtype == np.float64
    assert len(interval_boundaries(times, K=10)) == 9
    assert len(interval_boundaries(times, K=2)) == 1
    assert N_INTERVALS == 5
    with pytest.raises(ValueError, match="strictly increasing"):
        interval_boundaries([365.0] * 8 + [700.0, 900.0])
    for bad_k in (1, 0, 2.5, True):
        with pytest.raises(ValueError, match="K must be"):
            interval_boundaries(times, K=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="No train event"):
        interval_boundaries([])
    for bad in ([10.0, np.nan], [10.0, 0.0], [10.0, -5.0], [10.0, np.inf]):
        with pytest.raises(ValueError, match="finite and positive"):
            interval_boundaries(bad)


def test_time_column_first_in_years() -> None:
    """t_k (years) is column 0, in the features' dtype; features repeat exactly."""
    c = _hand_cohort()
    table = build_interval_table(
        c["X"], c["time"], c["event"], c["censor_time"], c["boundaries"]
    )
    assert list(table.X.columns) == [TIME_COLUMN, "a", "b"]
    assert isinstance(table.X.index, pd.RangeIndex)
    assert list(table.index.columns) == list(INDEX_COLUMNS)
    assert all(dtype == np.float32 for dtype in table.X.dtypes)
    expected_t = (table.index["t_days"].to_numpy() / 365.25).astype(np.float32)
    assert np.array_equal(table.X[TIME_COLUMN].to_numpy(), expected_t)
    assert DAYS_PER_YEAR == 365.25
    assert np.allclose(years_from_days([365.25, 730.5]), [1.0, 2.0])
    patient = table.index["patient"].to_numpy()
    assert np.array_equal(table.X[["a", "b"]].to_numpy(), c["X"].to_numpy()[patient])
    # The input is not modified.
    assert list(c["X"].columns) == ["a", "b"]
    # Four distinct time values: TabPFN types t_k as numerical.
    assert table.X[TIME_COLUMN].nunique() == 4

    # Numpy input: named columns, float64 kept.
    array = np.arange(14, dtype=np.float64).reshape(7, 2)
    t2 = build_interval_table(
        array, c["time"], c["event"], c["censor_time"], c["boundaries"]
    )
    assert list(t2.X.columns) == [TIME_COLUMN, "x0000", "x0001"]
    assert t2.X[TIME_COLUMN].dtype == np.float64
    # Integer features: the time column is float64, not truncated.
    ints = build_interval_table(
        array.astype(np.int64), c["time"], c["event"], c["censor_time"],
        c["boundaries"],
    )  # fmt: skip
    assert ints.X[TIME_COLUMN].dtype == np.float64
    assert ints.X[TIME_COLUMN].iloc[0] == pytest.approx(200 / 365.25)


def test_boundary_tables_match_pooled() -> None:
    c = _hand_cohort()
    args = (c["X"], c["time"], c["event"], c["censor_time"], c["boundaries"])
    pooled = build_interval_table(*args)
    tables = build_boundary_tables(*args)
    assert len(tables) == 4
    for k, tab in enumerate(tables, start=1):
        assert TIME_COLUMN not in tab.X.columns
        assert isinstance(tab.X.index, pd.RangeIndex)
        assert (tab.index["boundary"] == k).all()
        assert list(tab.index.columns) == list(INDEX_COLUMNS)
    stacked = pd.concat([t.index for t in tables], ignore_index=True)
    order = stacked.sort_values(["patient", "boundary"]).index.to_numpy()
    assert stacked.iloc[order].reset_index(drop=True).equals(pooled.index)
    y = np.concatenate([t.y for t in tables])[order]
    assert np.array_equal(y, pooled.y)
    X = pd.concat([t.X for t in tables], ignore_index=True).iloc[order]
    assert X.reset_index(drop=True).equals(pooled.X.drop(columns=TIME_COLUMN))
    # The last boundary has a single row (the converter with C = ∞).
    assert len(tables[3].y) == 1 and tables[3].y.tolist() == [1]


def test_predict_at_layout_and_shapes() -> None:
    """predict_at feeds the model the pooled layout; t is in days."""
    c = _hand_cohort()
    model = _FixedModel()
    p = predict_at(model, c["X"], c["boundaries"])
    assert p.shape == (7, 4)
    t_years = c["boundaries"] / 365.25
    a = c["X"]["a"].to_numpy(np.float64)
    z = 2.0 * t_years[None, :].astype(np.float32) + a[:, None]
    assert np.allclose(p, 1.0 / (1.0 + np.exp(-z)), rtol=1e-6)
    # Class 1 is read from classes_ (column 0 here), and every time goes in
    # one call with the same columns as the training table.
    seen = model.seen[-1]
    assert len(model.seen) == 1 and len(seen) == 28
    table = build_interval_table(
        c["X"], c["time"], c["event"], c["censor_time"], c["boundaries"]
    )
    assert list(seen.columns) == list(table.X.columns)
    assert all(seen.dtypes == table.X.dtypes)
    scalar = predict_at(model, c["X"], 730.0)
    assert scalar.shape == (7,)
    assert np.allclose(scalar, 1.0 / (1.0 + np.exp(-(2.0 * 730 / 365.25 + a))))
    one = predict_at(model, c["X"], [730.0])
    assert one.shape == (7, 1) and np.allclose(one[:, 0], scalar)

    class NoPositive(_FixedModel):
        classes_ = np.array([0])

    with pytest.raises(ValueError, match="no class 1"):
        predict_at(NoPositive(), c["X"], 730.0)
    for bad in ([], [[1.0, 2.0]], [np.nan], [-1.0]):
        with pytest.raises(ValueError):
            predict_at(model, c["X"], bad)


def test_predict_at_with_sklearn_matches_table() -> None:
    """A real classifier fitted on the table predicts the same rows again."""
    X, time, event, censor, _ = _synthetic_cohort(200, 6, seed=2)
    bounds = interval_boundaries(time[event])
    table = build_interval_table(X, time, event, censor, bounds)
    model = LogisticRegression(max_iter=2000).fit(table.X, table.y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a feature-name mismatch would warn
        p = predict_at(model, X, bounds)
    direct = model.predict_proba(table.X)[:, 1]
    patient = table.index["patient"].to_numpy()
    k = table.index["boundary"].to_numpy() - 1
    assert np.allclose(p[patient, k], direct, rtol=0, atol=1e-12)
    # Off the boundaries: the model's interpolation in t, between neighbours
    # for this monotone-in-t model.
    mid = predict_at(model, X, (bounds[0] + bounds[1]) / 2)
    lo, hi = np.minimum(p[:, 0], p[:, 1]), np.maximum(p[:, 0], p[:, 1])
    assert bool(((mid >= lo - 1e-12) & (mid <= hi + 1e-12)).all())


def test_risk_from_survival() -> None:
    S = np.array([[0.9, 0.7, 0.7, 0.5], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert np.allclose(risk_from_survival(S), [0.3, 0.0, 1.0])
    with pytest.raises(ValueError, match="probabilities"):
        risk_from_survival([[0.5, 1.2]])
    with pytest.raises(ValueError, match="shape"):
        risk_from_survival([0.5, 0.4])
    with pytest.raises(ValueError, match="probabilities"):
        survival_from_probs([[0.1, np.nan]])
    with pytest.raises(ValueError, match="shape"):
        survival_from_probs(np.zeros((3, 0)))


def test_bad_tables() -> None:
    c = _hand_cohort()
    base = dict(c)

    def build(**change: Any) -> IntervalTable:
        args = {**base, **change}
        return build_interval_table(
            args["X"], args["time"], args["event"], args["censor_time"],
            args["boundaries"],
        )  # fmt: skip

    with pytest.raises(ValueError, match="C_i < T_i"):
        build(censor_time=np.where(c["event"], c["time"] - 1, c["time"]))
    with pytest.raises(ValueError, match="C_i != T_i"):
        build(censor_time=np.where(c["event"], c["censor_time"], c["time"] + 10))
    with pytest.raises(ValueError, match="NaN"):
        build(censor_time=np.full(7, np.nan))
    with pytest.raises(ValueError, match="values for 7 patients"):
        build(time=c["time"][:6])
    with pytest.raises(ValueError, match="0/1"):
        build(event=np.array([0, 1, 2, 0, 1, 0, 1]))
    with pytest.raises(ValueError, match="finite and non-negative"):
        build(time=np.where(np.arange(7) == 0, np.nan, c["time"]))
    with pytest.raises(ValueError, match="already has a column"):
        build(X=c["X"].rename(columns={"a": TIME_COLUMN}))
    with pytest.raises(ValueError, match="strictly increasing"):
        build(boundaries=[200.0, 200.0, 800.0])
    with pytest.raises(ValueError, match="finite and positive"):
        build(boundaries=[0.0, 200.0])
    with pytest.raises(ValueError, match="two-dimensional"):
        build(X=np.zeros(7))
    # 0/1 integers are accepted as event indicators.
    ints = build(event=c["event"].astype(int))
    assert np.array_equal(ints.y, build().y)
    with pytest.raises(ValueError, match="C_i < T_i"):
        build_boundary_tables(
            c["X"], c["time"], c["event"], c["time"] - 1, c["boundaries"]
        )


def test_interval_formulation_end_to_end() -> None:
    """Train on the pooled table, score the test patients' risk with C.

    A plain logistic regression with t as a feature (misspecified: the true
    hazard is exponential), on a cohort whose hazard depends on 5 features,
    ranks the test patients well, and its curves need no clip.
    """
    X, time, event, censor, lp = _synthetic_cohort(900, 10, seed=7)
    train = np.arange(900) < 600
    test = ~train
    bounds = interval_boundaries(time[train & event])
    table = build_interval_table(
        X[train], time[train], event[train], censor[train], bounds
    )
    model = LogisticRegression(max_iter=2000).fit(table.X, table.y)
    p = predict_at(model, X[test], bounds)
    S, frac = survival_from_probs(p)
    risk = risk_from_survival(S)
    c_index = concordance(make_structured_target(event[test], time[test]), risk)
    assert c_index > 0.75
    rho = stats.spearmanr(risk, lp[test]).statistic
    assert rho > 0.9
    # Monotone in t by construction of this model: nothing to clip.
    assert frac == 0.0


# -----------------------------------------------------------------------------
# Real cohort: outcomes and splits only (no proteome); counts only.
# -----------------------------------------------------------------------------

_REAL_INPUTS = (
    _ROOT / "data" / "interim" / "cohort.parquet",
    _ROOT / "data" / "interim" / "covariates_baseline.parquet",
    _ROOT / "data" / "interim" / "converter_followup.parquet",
    _ROOT / "data" / "interim" / "decline_slopes.parquet",
    _ROOT / "data" / "processed" / "cv_splits.pkl",
    _ROOT / "data" / "processed" / "cv_splits_rep5.pkl",
)


def _compose(config_name: str) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(_ROOT / "configs")):
        cfg = compose(config_name=config_name, return_hydra_config=True)
    HydraConfig.instance().set_config(cfg)
    return cfg


@pytest.mark.skipif(
    not all(path.exists() for path in _REAL_INPUTS),
    reason="real cohort, outcomes or split files not present",
)
def test_real_interval_tables() -> None:
    """The real outcomes: the interval tables of the 100 train folds.

    Under the main rule (C_i = end of the data) no converter
    loses a row at K = 5 in any train fold, so the table equals the one with
    C_i = ∞, as preregistered. The aggregates asserted here are the
    source of the reported numbers.
    """
    from tfm.data.repeated_splits import load_repeated_splits
    from tfm.training.nested_cv import load_cohort_data

    cfg = _compose("train_baselines")
    assert str(cfg.nested_cv.converter_censoring) == "data_end"
    rules = ("data_end", "last_visit", "phase_end")
    labels = {
        rule: load_cohort_data(cfg, with_proteomics=False, censoring_rule=rule).labels
        for rule in rules
    }
    splits = load_repeated_splits(cfg)
    bounds: dict[str, list[np.ndarray]] = {"outer": [], "inner": []}
    rows: dict[tuple[str, str], list[int]] = {}
    lost: dict[tuple[str, str], list[int]] = {}
    positives: dict[str, list[float]] = {"outer": [], "inner": []}
    for outer_folds in splits.values():
        for outer in outer_folds:
            trains = [("outer", outer["train_rids"])] + [
                ("inner", inner["train_rids"]) for inner in outer["inner_folds"]
            ]
            for level, rids in trains:
                main = labels["data_end"].loc[list(rids)]
                event = main["event"].to_numpy(bool)
                b = interval_boundaries(main["time"].to_numpy(np.float64)[event])
                bounds[level].append(b)
                for rule in rules:
                    lab = labels[rule].loc[list(rids)]
                    table = build_interval_table(
                        np.zeros((len(lab), 1)),
                        lab["time"].to_numpy(np.float64),
                        lab["event"].to_numpy(bool),
                        lab["censor_time"].to_numpy(np.float64),
                        b,
                    )
                    converter_rows = int(event[table.index["patient"]].sum())
                    rows.setdefault((level, rule), []).append(len(table.y))
                    lost.setdefault((level, rule), []).append(
                        4 * int(event.sum()) - converter_rows
                    )
                    if rule == "data_end":
                        positives[level].append(float(table.y.mean()))

    outer_b = np.vstack(bounds["outer"])
    inner_b = np.vstack(bounds["inner"])
    assert (len(outer_b), len(inner_b)) == (25, 75)
    # Four distinct boundaries everywhere (t_k typed numerical).
    n_distinct = {len(np.unique(b)) for b in bounds["outer"] + bounds["inner"]}
    assert n_distinct == {4}
    # Outer boundaries are whole days (136 events: integer quantile positions).
    assert bool((outer_b == np.round(outer_b)).all())
    assert np.median(outer_b, axis=0).tolist() == [362.0, 700.0, 796.0, 1471.0]
    assert outer_b.min(axis=0).tolist() == [352.0, 560.0, 749.0, 1457.0]
    assert outer_b.max(axis=0).tolist() == [370.0, 725.0, 1083.0, 1690.0]
    # Main rule: no converter row lost in any of the 100 folds.
    assert sum(lost[("outer", "data_end")]) + sum(lost[("inner", "data_end")]) == 0
    assert (min(rows[("outer", "data_end")]), max(rows[("outer", "data_end")])) == (
        992,
        1021,
    )
    assert (min(rows[("inner", "data_end")]), max(rows[("inner", "data_end")])) == (
        640,
        690,
    )
    share = [
        round(100 * min(positives["outer"]), 1),
        round(100 * max(positives["outer"]), 1),
    ]
    assert share == [26.8, 27.7]
    # Sensitivities: last visit drops converter rows in every outer fold;
    # the end of the ADNI phase drops a few in some folds even at K = 5.
    last = lost[("outer", "last_visit")]
    assert (min(last), max(last)) == (110, 127)
    phase_outer = lost[("outer", "phase_end")]
    phase_inner = lost[("inner", "phase_end")]
    n_phase = (sum(v > 0 for v in phase_outer), sum(v > 0 for v in phase_inner))
    assert (max(phase_outer), max(phase_inner)) == (13, 39)
    assert n_phase == (2, 16)
